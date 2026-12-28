"""Add weighted LoRA adapters to a base model (docs/CRITIC_MERGE.md).

    python scripts/merge_weighted.py --base checkpoints/v11/merged \
        --adapter checkpoints/v17/adapter:0.5 --adapter checkpoints/v15/adapter:0.5 --out checkpoints/mC/merged

Each adapter adds alpha * (lora_alpha / r) * B @ A to the weight it was trained on. All adapters must
have been trained on the same base (here v11). With one adapter at 1.0 this equals PEFT's
merge_and_unload; tests/test_critic_merge.py checks that on a tiny model.
"""
import argparse
import json
import os
import sys


def lora_pairs(adapter_dir):
    from safetensors.torch import load_file
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    if cfg.get("use_rslora"):
        scale = cfg["lora_alpha"] / cfg["r"] ** 0.5
    pairs = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            mod = k.split(".lora_A.")[0]
            b = sd.get(k.replace(".lora_A.", ".lora_B."))
            if b is None:
                raise SystemExit(f"{adapter_dir}: no lora_B for {k}")
            pairs[mod] = (v, b)
    return pairs, scale


def target_name(mod, names):
    m = mod[len("base_model.model."):] if mod.startswith("base_model.model.") else mod
    for cand in (m + ".weight", m.replace("model.", "", 1) + ".weight", "model." + m + ".weight"):
        if cand in names:
            return cand
    return None


def merge(model, adapters):
    import torch
    params = dict(model.named_parameters())
    for path, alpha in adapters:
        pairs, scale = lora_pairs(path)
        done = 0
        for mod, (A, B) in pairs.items():
            name = target_name(mod, params)
            if name is None:
                raise SystemExit(f"{path}: no weight in the base model for {mod}")
            p = params[name]
            with torch.no_grad():
                delta = (B.float() @ A.float()) * (scale * alpha)
                p.copy_((p.float() + delta.to(p.device)).to(p.dtype))
            done += 1
        print(f"added {path} x {alpha}: {done} weights")
    return model


def load_base(base, dtype):
    import transformers as tf
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(tf, cls_name, None)
        if cls is None:
            continue
        try:
            m = cls.from_pretrained(base, torch_dtype=dtype, device_map="cpu")
            print(f"loaded {base} with {cls_name}")
            return m
        except Exception as e:  # noqa: BLE001
            print(f"{cls_name} failed: {type(e).__name__}: {str(e)[:150]}")
    sys.exit("could not load the base model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", action="append", required=True, help="path:alpha (repeat)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    import torch
    import transformers as tf
    adapters = []
    for s in a.adapter:
        path, _, alpha = s.rpartition(":")
        adapters.append((path, float(alpha)))
    model = merge(load_base(a.base, getattr(torch, a.dtype)), adapters)
    model.save_pretrained(a.out, safe_serialization=True)
    for proc in ("AutoProcessor", "AutoTokenizer"):
        try:
            getattr(tf, proc).from_pretrained(a.base).save_pretrained(a.out)
        except Exception as e:  # noqa: BLE001
            print(f"{proc} not saved: {str(e)[:120]}")
    json.dump({"base": a.base, "adapters": adapters}, open(os.path.join(a.out, "merge_recipe.json"), "w"), indent=1)
    print(f"merged model saved to {a.out}")


if __name__ == "__main__":
    main()
