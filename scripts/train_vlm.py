"""LoRA fine-tuning of a vision-language model for per-view perception.

    python -m thor.perception_data export                         # results/perception/train_sft.jsonl
    python scripts/train_vlm.py --data results/perception/train_sft.jsonl \\
        --base Qwen/Qwen2.5-VL-3B-Instruct --out checkpoints/perception --merge

One image + one prompt per example (thor/perception_data.py: view_prompt), the answer
is the view's JSON label. The vision tower is frozen; LoRA goes on the language model's
linear layers. Loss on the answer only. With --merge, the adapter is merged and saved
with the processor to <out>/merged, ready for vLLM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--accum", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--max-pixels", type=int, default=640 * 360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()

    import torch
    import transformers as tf
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    proc = tf.AutoProcessor.from_pretrained(a.base, min_pixels=64 * 28 * 28, max_pixels=a.max_pixels)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    end = "<|im_end|>\n"

    def encode(r):
        img = Image.open(r["image"]).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt"]}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = proc(text=[prompt + r["answer"] + end], images=[img], return_tensors="pt")
        n_prompt = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
        labels = full["input_ids"].clone()
        labels[:, :n_prompt] = -100
        full["labels"] = labels
        return full

    model = tf.AutoModelForImageTextToText.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map={"": 0},
                                                           attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, target_modules="all-linear",
                     exclude_modules=r".*(visual|vision|merger|lm_head).*", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    order = []
    for e in range(math.ceil(a.epochs)):
        idx = list(range(len(rows)))
        random.Random(a.seed + e).shuffle(idx)
        if e + 1 > a.epochs:
            idx = idx[: int(len(idx) * (a.epochs - e))]
        order += idx
    steps = math.ceil(len(order) / a.accum)
    warm = max(1, int(0.03 * steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    print(f"{len(rows)} views, {len(order)} examples over {a.epochs} epochs, {steps} optimizer steps")

    model.train()
    t0, run = time.time(), 0.0
    for step in range(steps):
        chunk = order[step * a.accum:(step + 1) * a.accum]
        tot = 0.0
        for i in chunk:
            batch = {k: v.to("cuda") for k, v in encode(rows[i]).items()}
            loss = model(**batch).loss / len(chunk)
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run += tot
        if (step + 1) % 10 == 0 or step + 1 == steps:
            el = time.time() - t0
            print(f"step {step + 1}/{steps}  loss {run / ((step % 10) + 1):.4f}  {el / 60:.1f} min, "
                  f"~{el / (step + 1) * (steps - step - 1) / 60:.0f} min left", flush=True)
            run = 0.0
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    with open(os.path.join(a.out, "train_args.json"), "w") as f:
        json.dump(vars(a) | {"views": len(rows), "steps": steps}, f, indent=1)
    print(f"adapter -> {os.path.join(a.out, 'adapter')}")
    if a.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(os.path.join(a.out, "merged"), safe_serialization=True)
        proc.save_pretrained(os.path.join(a.out, "merged"))
        print(f"merged model -> {os.path.join(a.out, 'merged')}")


if __name__ == "__main__":
    main()
