"""GRPO with the simulator as the reward (roadmap step 3, v12).

Each step samples prompts from the RL pool (aadesh_sim.rewards.build_pool), generates a
group of completions per prompt with the current policy, and scores each one by running it
in the simulator (aadesh_sim.rewards.reward). Advantages are rewards standardised within
each group. The update is the on-policy policy gradient with a per-token KL penalty to the
starting model (the LoRA switched off). Groups whose completions all score the same carry
no signal and are skipped.

Everything runs in one Hugging Face model on one GPU: generation with the adapter on,
reference log-probs with it off. That is slower than a separate vLLM engine but needs no
weight syncing.

    python scripts/grpo.py --pool data/v12/rl_pool.jsonl --base checkpoints/v12sft/merged \\
        --out checkpoints/v12rl/adapter --steps 120
    python scripts/grpo.py ... --steps 2 --prompts 2 --group 4      # smoke test: timing and memory
"""

import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.rewards import record_messages, reward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--base", required=True, help="merged starting model (the reference)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--prompts", type=int, default=6, help="prompts per step")
    ap.add_argument("--group", type=int, default=6, help="completions per prompt")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty to the starting model")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--gen-batch", type=int, default=12)
    ap.add_argument("--max-prompt-tokens", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    import transformers as tf
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = tf.AutoTokenizer.from_pretrained(a.base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    print(f"{len(pool)} prompts in the pool")

    model = None
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(tf, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map={"": 0},
                                        attn_implementation="sdpa")
            print(f"loaded {a.base} with {cls_name}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"{cls_name} failed: {type(e).__name__}: {str(e)[:150]}")
    if model is None:
        raise SystemExit("could not load the model")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules="all-linear",
                     exclude_modules=r".*(visual|vision|merger|lm_head).*", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    end_id = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id

    def prompt_ids(rec):
        text = tok.apply_chat_template(record_messages(rec), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def generate(ids_list):
        model.eval()
        outs = []
        for k in range(0, len(ids_list), a.gen_batch):
            chunk = ids_list[k:k + a.gen_batch]
            L = max(len(x) for x in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, x in enumerate(chunk):
                inp[i, L - len(x):] = torch.tensor(x)
                att[i, L - len(x):] = 1
            g = model.generate(input_ids=inp.cuda(), attention_mask=att.cuda(), do_sample=True,
                               temperature=a.temperature, top_p=1.0, top_k=0, max_new_tokens=a.max_new_tokens,
                               pad_token_id=tok.pad_token_id, eos_token_id=end_id, use_cache=True)
            for i in range(len(chunk)):
                c = g[i, L:].tolist()
                if end_id in c:
                    c = c[: c.index(end_id) + 1]
                c = [t for t in c if t != tok.pad_token_id] or [end_id]
                outs.append(c)
        return outs

    def seq_logps(p, c, adapter=True):
        inp = torch.tensor([p + c], device="cuda")
        k = len(c) + 1
        if adapter:
            out = model(input_ids=inp, logits_to_keep=k, use_cache=False)
        else:
            with model.disable_adapter():
                out = model(input_ids=inp, logits_to_keep=k, use_cache=False)
        logits = out.logits[0, -k:-1].float()
        return torch.log_softmax(logits, -1).gather(1, torch.tensor(c, device="cuda")[:, None])[:, 0]

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "rl_log.jsonl"), "a", encoding="utf-8")
    order = list(range(len(pool)))
    random.shuffle(order)
    cursor = 0
    for step in range(1, a.steps + 1):
        t0 = time.time()
        recs = []
        while len(recs) < a.prompts:
            rec = pool[order[cursor % len(order)]]
            cursor += 1
            p = prompt_ids(rec)
            if len(p) <= a.max_prompt_tokens:
                recs.append((rec, p))
        ids = [p for _, p in recs for _ in range(a.group)]
        comps = generate(ids)
        t_gen = time.time() - t0
        texts = [tok.decode(c, skip_special_tokens=True) for c in comps]
        rewards = []
        for j, text in enumerate(texts):
            try:
                rewards.append(reward(recs[j // a.group][0], text))
            except Exception as e:  # noqa: BLE001  (a crash in scoring must not stop training)
                print(f"reward error ({type(e).__name__}: {str(e)[:80]}); scored -1")
                rewards.append(-1.0)
        # group-standardised advantages
        adv, live = [], 0
        for g in range(a.prompts):
            r = rewards[g * a.group:(g + 1) * a.group]
            mu = sum(r) / len(r)
            sd = math.sqrt(sum((x - mu) ** 2 for x in r) / len(r))
            if sd < 1e-6:
                adv += [0.0] * len(r)
            else:
                live += 1
                adv += [(x - mu) / (sd + 1e-4) for x in r]
        model.train()
        opt.zero_grad(set_to_none=True)
        n_live = sum(1 for x in adv if x != 0.0)
        kl_sum, tok_n = 0.0, 0
        for j, (A, c) in enumerate(zip(adv, comps)):
            if A == 0.0:
                continue
            p = ids[j]
            with torch.no_grad():
                ref = seq_logps(p, c, adapter=False)
            lp = seq_logps(p, c, adapter=True)
            d = ref - lp
            kl = torch.exp(d) - d - 1.0
            loss = (-(A * lp) + a.beta * kl).mean() / max(1, n_live)
            loss.backward()
            kl_sum += float(kl.mean())
            tok_n += 1
        if n_live:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
        rec = {"step": step, "mean_reward": round(sum(rewards) / len(rewards), 4),
               "live_groups": live, "groups": a.prompts, "kl": round(kl_sum / max(1, tok_n), 5),
               "gen_s": round(t_gen, 1), "step_s": round(time.time() - t0, 1),
               "kinds": [r["kind"] for r, _ in recs]}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"step {step}/{a.steps}: reward {rec['mean_reward']:+.3f}  live groups {live}/{a.prompts}  "
              f"kl {rec['kl']:.4f}  gen {rec['gen_s']}s  step {rec['step_s']}s")
        if step % a.save_every == 0 or step == a.steps:
            model.save_pretrained(a.out)
    print(f"saved the RL adapter to {a.out}")


if __name__ == "__main__":
    main()
