"""Merge an AutoScientist LoRA adapter into the base model -> full weights.

Needed for the Hugging Face / Kaggle release anyway, and the most reliable way
to evaluate with vLLM if its LoRA support for Qwen 3.5 gives trouble.

    python scripts/merge_adapter.py --adapter checkpoints/pilot/best-checkpoint.tgz \
        --base Qwen/Qwen3.5-4B --out checkpoints/pilot/merged
    python scripts/predict.py --data data/generated/test_heldout.jsonl \
        --model checkpoints/pilot/merged --out preds_pilot_heldout.jsonl

Requires: pip install -e ".[models]" peft
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import prepare_adapter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="adapter folder or the downloaded .tgz")
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    import transformers as tf

    adapter = prepare_adapter(a.adapter)
    model = None
    # Qwen 3.5 is a vision-language model: load the full model class so the
    # adapter's module names match (it was trained on the full model).
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM"):
        cls = getattr(tf, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="cpu")
            print(f"loaded base with {cls_name}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"{cls_name} failed: {type(e).__name__}: {str(e)[:150]}")
    if model is None:
        sys.exit("could not load the base model")

    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    for proc_name in ("AutoProcessor", "AutoTokenizer"):
        try:
            getattr(tf, proc_name).from_pretrained(a.base).save_pretrained(a.out)
        except Exception as e:  # noqa: BLE001
            print(f"{proc_name} not saved: {str(e)[:120]}")
    print(f"merged model saved to {a.out}")


if __name__ == "__main__":
    main()
