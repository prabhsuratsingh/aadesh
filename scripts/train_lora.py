"""LoRA fine-tuning on Aadesh SFT rows, on one GPU, without AutoScientist.

    python scripts/train_lora.py --data data/v7/sft_train.jsonl \\
        --base prabhsurat/aadesh-qwen3.5-4b --out checkpoints/v7/adapter
    python scripts/merge_adapter.py --adapter checkpoints/v7/adapter \\
        --base prabhsurat/aadesh-qwen3.5-4b --out checkpoints/v7/merged

Rows are the repo's SFT format: {"prompt": system + "\\n\\nScene:..." , "completion": json}.
Each prompt is split back into its system and user parts and rendered with the model's
chat template exactly as scripts/predict.py renders it at inference (thinking off), so
training and evaluation see the same text. Loss is on the completion only.

Qwen 3.5 is a vision-language model: the full model class is loaded (so the adapter's
module names match merge_adapter.py) and LoRA goes on every linear layer except the
vision tower.

Speed (since v17). The optimizer steps are the same as before: the same rows in the same steps,
loss summed over completion tokens and divided by the step's completion tokens. Inside a step,
rows now run in left-padded micro-batches instead of one at a time (``--micro-tokens``; 0 = the
old one-row path). Safeguards, so an unattended run does not break:
- **Self-check before training:** per-row losses from micro-batches must match one-row losses
  (relative difference < 2%) on rows of varied length. Two position-id modes are tried; if neither
  matches, training falls back to one row at a time and says so.
- **Out of memory:** a micro-batch that runs out of memory is split in half and retried, and the
  budget is halved for the rest of the run. Only a single row running out of memory stops training,
  as it always would have.
- **Resume:** every ``--save-every`` steps the adapter, optimizer, scheduler and step are written
  atomically to ``<out>/resume``; a restarted run with the same data and settings continues from
  there.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time


def split_prompt(prompt: str):
    i = prompt.find("\n\nScene:\n")
    if i < 0:
        raise ValueError("prompt has no 'Scene:' section")
    return prompt[:i], prompt[i + 2:]


# ---------------------------------------------------------------- plan (unchanged from before v17)
def build_plan(examples, batch_tokens: int, epochs: float, seed: int):
    def batches(epoch_seed):
        idx = list(range(len(examples)))
        random.Random(epoch_seed).shuffle(idx)
        out = []
        for k in range(0, len(idx), 256):   # sort within chunks of 256 by length, then pack up to batch-tokens
            chunk = sorted(idx[k:k + 256], key=lambda i: len(examples[i][0]) + len(examples[i][1]))
            cur, total = [], 0
            for i in chunk:
                L = len(examples[i][0]) + len(examples[i][1])
                if cur and total + L > batch_tokens:
                    out.append(cur)
                    cur, total = [], 0
                cur.append(i)
                total += L
            if cur:
                out.append(cur)
        random.Random(epoch_seed + 1).shuffle(out)
        return out
    plan = []
    full = int(epochs)
    for e in range(full):
        plan += batches(seed + e)
    frac = epochs - full
    if frac > 0:
        extra = batches(seed + full)
        plan += extra[: int(len(extra) * frac)]
    return plan


def microbatches(ids, examples, micro_tokens: int, logit_rows: int):
    """Split one optimizer step's rows into micro-batches: padded tokens (rows x longest) <= micro_tokens
    and kept logits (rows x longest completion) <= logit_rows. micro_tokens 0 = one row each."""
    if micro_tokens <= 0:
        return [[i] for i in ids]
    order = sorted(ids, key=lambda i: len(examples[i][0]) + len(examples[i][1]))
    out, cur, longest, longest_c = [], [], 0, 0
    for i in order:
        L = len(examples[i][0]) + len(examples[i][1])
        c = len(examples[i][1]) + 1
        nl, nc = max(longest, L), max(longest_c, c)
        if cur and ((len(cur) + 1) * nl > micro_tokens or (len(cur) + 1) * nc > logit_rows):
            out.append(cur)
            cur, nl, nc = [], L, c
        cur.append(i)
        longest, longest_c = nl, nc
    if cur:
        out.append(cur)
    return out


def micro_loss(model, examples, mb, pad_id, device, pos_mode="mask"):
    """Summed completion cross-entropy for a micro-batch (left padding) and per-row sums.

    Left padding puts every completion at the end, so only the last k positions need vocabulary
    logits (Qwen 3.5's vocabulary is ~248k). pos_mode "mask" passes position ids counted over the
    real tokens; "none" lets the model compute them."""
    import torch
    fake = os.environ.get("AADESH_FAKE_OOM_ROWS")   # test hook: pretend batches above N rows run out of memory
    if fake and len(mb) > int(fake) and (model.training or os.environ.get("AADESH_FAKE_OOM_EVAL")):
        raise (getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError)("fake OOM (test hook)")
    lens = [len(examples[i][0]) + len(examples[i][1]) for i in mb]
    T = max(lens)
    k = max(len(examples[i][1]) for i in mb) + 1
    inp = torch.full((len(mb), T), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((len(mb), T), dtype=torch.long, device=device)
    for r, i in enumerate(mb):
        p, c = examples[i]
        inp[r, T - lens[r]:] = torch.tensor(p + c, device=device)
        att[r, T - lens[r]:] = 1
    kw = {"input_ids": inp, "use_cache": False}
    if len(mb) > 1:
        kw["attention_mask"] = att
        if pos_mode == "mask":
            kw["position_ids"] = (att.cumsum(-1) - 1).clamp(min=0)
    try:
        out = model(**kw, logits_to_keep=k)
        logits = out.logits[:, -k:]
    except TypeError:   # older model classes without logits_to_keep
        out = model(**kw)
        logits = out.logits[:, -k:]
    total, per_row = 0.0, []
    for r, i in enumerate(mb):
        c = examples[i][1]
        lg = logits[r, k - len(c) - 1:k - 1].float()
        loss = torch.nn.functional.cross_entropy(lg, torch.tensor(c, device=device), reduction="sum")
        per_row.append(loss)
        total = total + loss
    return total, per_row


def self_check(model, examples, pad_id, device, micro_tokens, logit_rows, n=12, seed=0):
    """Pick a position-id mode under which batched losses equal one-row losses; None = fall back."""
    import torch
    rng = random.Random(seed)
    by_len = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + len(examples[i][1]))
    pick = sorted({by_len[int(q * (len(by_len) - 1))] for q in [rng.random() for _ in range(n)]} | {by_len[0], by_len[-1]})
    mbs = [mb for mb in microbatches(pick, examples, micro_tokens, logit_rows) if len(mb) > 1]
    if not mbs:   # rows too long to batch: force pairs, still within budget if possible
        mbs = [pick[j:j + 2] for j in range(0, len(pick) - 1, 2)]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            single = {i: micro_loss(model, examples, [i], pad_id, device)[0].item() for mb in mbs for i in mb}
            for mode in ("mask", "none"):
                worst = 0.0
                for mb in mbs:
                    _, rows = micro_loss(model, examples, mb, pad_id, device, mode)
                    for i, l in zip(mb, rows):
                        diff = abs(l.item() - single[i])
                        # relative, or per completion token (bf16 noise on near-zero losses is not a mismatch)
                        d = min(diff / max(1e-6, abs(single[i])), diff / len(examples[i][1]))
                        worst = d if not math.isfinite(d) else max(worst, d)   # NaN must fail, not vanish
                        if not math.isfinite(worst):
                            break
                print(f"self-check, position ids '{mode}': worst relative difference {worst:.4f} "
                      f"over {sum(len(m) for m in mbs)} rows in {len(mbs)} micro-batches", flush=True)
                if math.isfinite(worst) and worst < 0.02:
                    return mode
    finally:
        model.train(was_training)
    return None


# ---------------------------------------------------------------- resume
def _fingerprint(a, examples, steps):
    return {"data": os.path.abspath(a.data), "rows": len(examples), "steps": steps, "epochs": a.epochs, "lr": a.lr,
            "rank": a.rank, "alpha": a.alpha, "batch_tokens": a.batch_tokens, "seed": a.seed, "base": a.base}


def save_resume(out_dir, model, opt, sched, step, fp):
    import torch
    from peft import get_peft_model_state_dict
    tmp, final = os.path.join(out_dir, "resume.tmp"), os.path.join(out_dir, "resume")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    torch.save({"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "step": step, "fingerprint": fp}, os.path.join(tmp, "state.pt"))
    old = os.path.join(out_dir, "resume.old")
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(final):
        os.replace(final, old)       # a crash from here on still leaves resume.old to fall back on
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)


def load_resume(out_dir, model, opt, sched, fp):
    import torch
    from peft import set_peft_model_state_dict
    path = os.path.join(out_dir, "resume", "state.pt")
    if not os.path.exists(path):
        path = os.path.join(out_dir, "resume.old", "state.pt")
    if not os.path.exists(path):
        return 0
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("fingerprint") != fp:
        print("resume state is from a different run (data or settings changed): starting over", flush=True)
        return 0
    set_peft_model_state_dict(model, st["adapter"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    print(f"resuming after step {st['step']}", flush=True)
    return int(st["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="prabhsurat/aadesh-qwen3.5-4b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-tokens", type=int, default=16384, help="tokens per optimizer step")
    ap.add_argument("--micro-tokens", type=int, default=8192,
                    help="padded tokens per micro-batch inside a step (0 = one row at a time, the pre-v17 path)")
    ap.add_argument("--logit-rows", type=int, default=4096, help="max rows x completion length of kept logits")
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N rows (smoke test)")
    ap.add_argument("--save-every", type=int, default=200, help="optimizer steps between resume points")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    import transformers as tf
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = tf.AutoTokenizer.from_pretrained(a.base)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[: a.limit]

    # ---- tokenise: prompt via the chat template (as predict.py), completion + end of turn
    end = tok.eos_token or "<|im_end|>"
    examples, dropped = [], 0
    for r in rows:
        system, user = split_prompt(r["prompt"])
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        c_ids = tok(r["completion"] + end, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > a.max_len:
            dropped += 1
            continue
        examples.append((p_ids, c_ids))
    print(f"{len(examples)} rows ({dropped} longer than {a.max_len} tokens dropped)")
    n_tokens = sum(len(p) + len(c) for p, c in examples)
    print(f"{n_tokens / 1e6:.1f}M tokens per epoch")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids(end)

    # ---- model + LoRA (language model only)
    model = None
    dmap = {"": 0} if a.device == "cuda" else {"": a.device}
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(tf, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(a.base, torch_dtype=torch.bfloat16 if a.device == "cuda" else torch.float32,
                                        device_map=dmap, attn_implementation="sdpa")
            print(f"loaded {a.base} with {cls_name}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"{cls_name} failed: {type(e).__name__}: {str(e)[:150]}")
    if model is None:
        raise SystemExit("could not load the model")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules="all-linear",
                     exclude_modules=r".*(visual|vision|merger|lm_head).*", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    plan = build_plan(examples, a.batch_tokens, a.epochs, a.seed)
    steps = len(plan)
    warm = max(1, int(steps * a.warmup))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr,
                            weight_decay=a.weight_decay, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    print(f"{steps} optimizer steps, ~{a.batch_tokens} tokens each, warmup {warm}")

    micro = a.micro_tokens
    pos_mode = "mask"
    OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
    if micro > 0:
        pos_mode = None
        while micro >= 1024:
            try:
                pos_mode = self_check(model, examples, pad_id, a.device, micro, a.logit_rows, seed=a.seed)
                break
            except OOM:
                if a.device == "cuda":
                    torch.cuda.empty_cache()
                print(f"self-check ran out of memory at {micro} padded tokens; trying {micro // 2}", flush=True)
                micro //= 2
            except Exception as e:  # noqa: BLE001  (anything odd in the batched path: use the old one)
                print(f"self-check raised {type(e).__name__}: {str(e)[:200]}", flush=True)
                break
        if pos_mode is None:
            print("WARNING: the batched path is unavailable (see the self-check lines above); training one row at a time (pre-v17 path)",
                  flush=True)
            micro = 0
        else:
            print(f"micro-batches on: up to {micro} padded tokens, position ids '{pos_mode}'", flush=True)
        if a.device == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(a.out, exist_ok=True)
    fp = _fingerprint(a, examples, steps)
    start = load_resume(a.out, model, opt, sched, fp)
    model.train()
    t0, run_loss, n_since = time.time(), 0.0, 0

    def run_step(ids, n_tok):
        """All micro-batches of one optimizer step. Returns the summed loss, or raises OOM."""
        total = 0.0
        for mb in microbatches(ids, examples, micro, a.logit_rows):   # gradient accumulation
            loss, _ = micro_loss(model, examples, mb, pad_id, a.device, pos_mode)
            (loss / n_tok).backward()
            total += loss.item()
        return total

    for step in range(start + 1, steps + 1):
        ids = plan[step - 1]
        n_tok = sum(len(examples[i][1]) for i in ids)
        while True:   # a failed attempt leaves partial gradients: clear them and redo the whole step
            try:
                step_loss = run_step(ids, n_tok)
            except OOM:
                opt.zero_grad(set_to_none=True)
                if a.device == "cuda":
                    torch.cuda.empty_cache()
                if micro == 0:
                    raise   # a single row does not fit: the pre-v17 path would fail too
                micro = micro // 2 if micro // 2 >= 1024 else 0
                print(f"step {step}: out of memory; micro-batch budget now {micro or 'one row at a time'}", flush=True)
                continue
            if not math.isfinite(step_loss) and micro > 0:
                opt.zero_grad(set_to_none=True)
                micro = 0
                print(f"step {step}: non-finite loss with micro-batches; one row at a time from now on", flush=True)
                continue
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run_loss += step_loss / n_tok
        n_since += 1
        if step % 20 == 0 or step == steps:
            el = time.time() - t0
            done = step - start
            print(f"step {step}/{steps}  loss {run_loss / n_since:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{el / 60:.1f} min, ~{el / done * (steps - step) / 60:.0f} min left", flush=True)
            run_loss, n_since = 0.0, 0
        if step % a.save_every == 0 and step < steps:
            save_resume(a.out, model, opt, sched, step, fp)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "train_args.json"), "w") as f:
        json.dump(vars(a) | {"rows": len(examples), "steps": steps, "micro_tokens_used": micro,
                             "position_ids": pos_mode if micro else None}, f, indent=1)
    shutil.rmtree(os.path.join(a.out, "resume"), ignore_errors=True)
    print(f"adapter saved to {a.out}")


if __name__ == "__main__":
    main()
