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
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time


def split_prompt(prompt: str):
    i = prompt.find("\n\nScene:\n")
    if i < 0:
        raise ValueError("prompt has no 'Scene:' section")
    return prompt[:i], prompt[i + 2:]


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
    ap.add_argument("--batch-tokens", type=int, default=16384, help="tokens per optimizer step (rows run one at a time, so memory does not grow with it)")
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N rows (smoke test)")
    ap.add_argument("--save-every", type=int, default=500, help="optimizer steps")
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

    # ---- model + LoRA (language model only)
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
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules="all-linear",
                     exclude_modules=r".*(visual|vision|merger|lm_head).*", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    # ---- optimizer steps: groups of rows up to ~batch-tokens (run one row at a time)
    def batches(epoch_seed):
        idx = list(range(len(examples)))
        random.Random(epoch_seed).shuffle(idx)
        # sort within chunks of 256 by length, then pack up to batch-tokens
        out = []
        for k in range(0, len(idx), 256):
            chunk = sorted(idx[k:k + 256], key=lambda i: len(examples[i][0]) + len(examples[i][1]))
            cur, total = [], 0
            for i in chunk:
                L = len(examples[i][0]) + len(examples[i][1])
                if cur and total + L > a.batch_tokens:
                    out.append(cur)
                    cur, total = [], 0
                cur.append(i)
                total += L
            if cur:
                out.append(cur)
        random.Random(epoch_seed + 1).shuffle(out)
        return out

    def forward_loss(i):
        """Summed loss over one row's completion tokens.

        One row per forward pass (no padding), and vocabulary logits only for the
        completion: Qwen 3.5's vocabulary is ~248k, so logits for a whole 8k-token
        batch alone would need ~8 GB."""
        p, c = examples[i]
        inp = torch.tensor([p + c], device="cuda")
        k = len(c) + 1
        try:
            out = model(input_ids=inp, logits_to_keep=k, use_cache=False)
        except TypeError:  # older model classes without logits_to_keep
            out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, -k:-1].float()
        return torch.nn.functional.cross_entropy(logits, torch.tensor(c, device="cuda"), reduction="sum"), len(c)

    plan = []
    full = int(a.epochs)
    for e in range(full):
        plan += batches(a.seed + e)
    frac = a.epochs - full
    if frac > 0:
        extra = batches(a.seed + full)
        plan += extra[: int(len(extra) * frac)]
    steps = len(plan)
    warm = max(1, int(steps * a.warmup))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr,
                            weight_decay=a.weight_decay, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    print(f"{steps} optimizer steps, ~{a.batch_tokens} tokens each, warmup {warm}")

    os.makedirs(a.out, exist_ok=True)
    model.train()
    t0, run_loss = time.time(), 0.0
    for step, ids in enumerate(plan, 1):
        n_tok = sum(len(examples[i][1]) for i in ids)
        step_loss = 0.0
        for i in ids:  # gradient accumulation, one row at a time
            loss, _ = forward_loss(i)
            (loss / n_tok).backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run_loss += step_loss / n_tok
        if step % 20 == 0 or step == steps:
            el = time.time() - t0
            print(f"step {step}/{steps}  loss {run_loss / (20 if step % 20 == 0 else step % 20):.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{el / 60:.1f} min, ~{el / step * (steps - step) / 60:.0f} min left", flush=True)
            run_loss = 0.0
        if step % a.save_every == 0:
            model.save_pretrained(os.path.join(a.out, f"step_{step}"))
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "train_args.json"), "w") as f:
        json.dump(vars(a) | {"rows": len(examples), "steps": steps}, f, indent=1)
    print(f"adapter saved to {a.out}")


if __name__ == "__main__":
    main()
