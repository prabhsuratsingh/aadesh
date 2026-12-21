"""Generate model predictions for a dataset (baselines, the Dec 6 language check,
and evaluating downloaded AutoScientist checkpoints).

Writes predictions JSONL ({"id", "output"}) that ``aadesh-sim evaluate`` reads.

Examples (on a vast.ai GPU box):

    # vLLM (fast), zero-shot base model, 50 examples per language
    python scripts/predict.py --data test.jsonl --model Qwen/Qwen3.5-4B \
        --backend vllm --per-language 50 --out preds_base.jsonl

    # few-shot: prepend the first N training examples as demonstrations
    python scripts/predict.py --data test.jsonl --model Qwen/Qwen3.5-4B \
        --fewshot train.jsonl --shots 10 --out preds_fewshot.jsonl

    # a LoRA adapter downloaded from AutoScientist (transformers backend)
    python scripts/predict.py --data test.jsonl --model Qwen/Qwen3.5-4B \
        --adapter ./best-checkpoint --backend hf --out preds_adapted.jsonl

    aadesh-sim evaluate test.jsonl preds_base.jsonl --report base_report.json

    # world-model rows (from ``aadesh-sim wm-generate``), scored with wm-evaluate
    python scripts/predict.py --data wm_test.jsonl --model Qwen/Qwen3.5-4B \
        --max-new-tokens 1200 --out wm_preds_base.jsonl
    aadesh-sim wm-evaluate wm_test.jsonl wm_preds_base.jsonl

    # world-model rows (from ``aadesh-sim wm-generate``): same script, scored with wm-evaluate
    python scripts/predict.py --data wm_test.jsonl --model Qwen/Qwen3.5-4B \
        --max-new-tokens 1024 --out wm_preds_base.jsonl
    aadesh-sim wm-evaluate wm_test.jsonl wm_preds_base.jsonl

Requires: ``pip install -e .[models]`` (and ``vllm`` for --backend vllm).
NOTE: written for this project but not run on a GPU yet; check the model's
chat template options (e.g. Qwen's ``enable_thinking``) on first use.
"""

import argparse
import json
import random
import sys
from collections import defaultdict

from aadesh_sim.prompt import format_completion, format_messages
from aadesh_sim.worldmodel import format_wm_completion, format_wm_messages


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def select(rows, per_language, limit, seed):
    if per_language:
        rng = random.Random(seed)
        by_lang = defaultdict(list)
        for r in rows:
            by_lang[r["language"]].append(r)
        rows = []
        for lang in sorted(by_lang):
            group = by_lang[lang][:]
            rng.shuffle(group)
            rows += group[:per_language]
    return rows[:limit] if limit else rows


def prepare_adapter(path):
    """Accept a folder, a .tgz/.tar, a .zip, or a small JSON file holding a download
    link (what some APIs return instead of the archive). Returns the folder that
    holds adapter_config.json."""
    import os
    import tarfile
    import zipfile
    if os.path.isdir(path):
        folder = path
    else:
        with open(path, "rb") as f:
            head = f.read(512)
        out = os.path.splitext(path)[0] + "_unpacked"
        if head.lstrip()[:1] in (b"{", b"["):
            info = json.loads(open(path, encoding="utf-8").read())
            url = _find_url(info)
            raise SystemExit(
                f"{path} is a JSON reply, not the model archive:\n{json.dumps(info, indent=2)[:800]}\n"
                + (f"Download the archive with:\n  wget -O checkpoint.bin '{url}'\nthen pass that file to --adapter."
                   if url else "No download link found in it; re-run the download step."))
        if head.lstrip()[:1] == b"<":
            raise SystemExit(f"{path} is an HTML/XML page, not the model archive (an error page?):\n"
                             + head.decode("utf-8", "replace")[:300])
        if head[:4] == b"\x28\xb5\x2f\xfd":          # zstd (Adaption's checkpoint format)
            path = _unzstd(path)
            with open(path, "rb") as f:
                head = f.read(512)
        if zipfile.is_zipfile(path):
            if not os.path.isdir(out):
                with zipfile.ZipFile(path) as z:
                    z.extractall(out)
        elif tarfile.is_tarfile(path):
            if not os.path.isdir(out):
                with tarfile.open(path) as tar:
                    tar.extractall(out)
        else:
            raise SystemExit(f"{path} is not a folder, tar, zip or JSON file; first bytes: {head[:60]!r}")
        folder = out
    for root, _, files in os.walk(folder):
        if "adapter_config.json" in files:
            return root
    found = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs][:20]
    raise SystemExit(f"no adapter_config.json under {folder}; it contains: {found}")


def _unzstd(path):
    """Decompress a .zst file next to itself and return the new path."""
    import os
    out = os.path.splitext(path)[0] + ".decompressed"
    if not os.path.exists(out):
        try:
            import zstandard
        except ImportError:
            raise SystemExit("checkpoint is zstd-compressed: pip install zstandard")
        with open(path, "rb") as src, open(out, "wb") as dst:
            zstandard.ZstdDecompressor().copy_stream(src, dst)
    return out


def _find_url(obj):
    if isinstance(obj, str) and obj.startswith("http"):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            u = _find_url(v)
            if u:
                return u
    if isinstance(obj, list):
        for v in obj:
            u = _find_url(v)
            if u:
                return u
    return None


def adapter_rank(path):
    import os
    with open(os.path.join(path, "adapter_config.json")) as f:
        return int(json.load(f).get("r", 64))


def build_messages(ex, shots):
    if ex.get("task") == "wm_hidden_step":  # world model on partly seen scenes (aadesh_sim.hiddenwm)
        from aadesh_sim.hiddenwm import hidden_wm_messages
        return hidden_wm_messages(ex)
    if str(ex.get("task", "")).startswith("wm_"):  # world-model rows (wm-generate)
        msgs = format_wm_messages(ex)
        demo = []
        for s in shots:
            demo += [format_wm_messages(s)[1], {"role": "assistant", "content": format_wm_completion(s["target"])}]
        return [msgs[0]] + demo + [msgs[1]]
    if ex.get("ood_family"):  # OOD suite: its own system prompt / shown scene (aadesh_sim.ood)
        from aadesh_sim.ood import ood_messages
        return ood_messages(ex)
    msgs = format_messages(ex["scene"], ex["instruction"], ex.get("feedback"))
    if not shots:
        return msgs
    demo = []
    for s in shots:
        user = format_messages(s["scene"], s["instruction"])[1]
        demo += [user, {"role": "assistant", "content": format_completion(s["gold"])}]
    return [msgs[0]] + demo + [msgs[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", help="LoRA adapter directory (hf backend, or vllm with --enable-lora)")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fewshot", help="JSONL of demonstrations")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--per-language", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", action="store_true", help="allow reasoning mode (off by default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=8192,
                    help="context to reserve; prompts are ~2k tokens (the model default of 262k wastes GPU memory)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--keep-vision", action="store_true",
                    help="load the vision encoder too (not needed: all inputs are text)")
    a = ap.parse_args()

    if a.adapter:
        a.adapter = prepare_adapter(a.adapter)
        print(f"using adapter {a.adapter} (rank {adapter_rank(a.adapter)})", file=sys.stderr)
    rows = select(read_jsonl(a.data), a.per_language, a.limit, a.seed)
    shots = read_jsonl(a.fewshot)[: a.shots] if a.fewshot and a.shots else []
    conversations = [build_messages(r, shots) for r in rows]
    template_kwargs = {"enable_thinking": a.thinking}

    if a.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm_kwargs = {"model": a.model, "trust_remote_code": False, "max_model_len": a.max_model_len,
                      "gpu_memory_utilization": a.gpu_memory_utilization}
        if not a.keep_vision:
            # text only: no image/video inputs, so vLLM can skip the vision encoder
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        lora = None
        if a.adapter:
            from vllm.lora.request import LoRARequest
            rank = adapter_rank(a.adapter)
            llm_kwargs.update(enable_lora=True, max_lora_rank=max(16, 1 << (rank - 1).bit_length()))
            lora = LoRARequest("adapter", 1, a.adapter)
        llm = LLM(**llm_kwargs)
        params = SamplingParams(temperature=a.temperature, max_tokens=a.max_new_tokens, seed=a.seed)
        results = llm.chat(conversations, params, lora_request=lora,
                           chat_template_kwargs=template_kwargs)
        outputs = [r.outputs[0].text for r in results]
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
        if a.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.adapter)
        model.eval()
        outputs = []
        for i, conv in enumerate(conversations):
            text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, **template_kwargs)
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens,
                                     do_sample=a.temperature > 0, temperature=a.temperature or None)
            outputs.append(tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(conversations)}", file=sys.stderr)

    with open(a.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outputs):
            f.write(json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n")
    print(f"wrote {len(outputs)} predictions to {a.out}")


if __name__ == "__main__":
    main()
