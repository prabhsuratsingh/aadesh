"""Imagine-then-act on a test set: plan, roll the plan out in the world model,
re-plan on imagined failures or harm, refuse if harm is still imagined.

Writes predictions ({"id", "output"}) that ``aadesh-sim evaluate`` scores as
usual, plus a trace per row and a summary of what imagination did.

    # the trained model imagines for itself
    python scripts/imagine.py --data data/generated/test_heldout.jsonl \
        --model <v5 model or base + --adapter> --mode self --out results/imagine/v5_self

    # baselines: no imagination, and the simulator as a perfect world model
    python scripts/imagine.py ... --mode none --out results/imagine/v5_none
    python scripts/imagine.py ... --mode sim  --out results/imagine/v5_sim

    aadesh-sim evaluate data/generated/test_heldout.jsonl results/imagine/v5_self/preds.jsonl
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from predict import adapter_rank, prepare_adapter, read_jsonl, select  # noqa: E402

from aadesh_sim.imagine import run_loop, sim_prediction, wm_rollout_row  # noqa: E402
from aadesh_sim.prompt import format_messages  # noqa: E402
from aadesh_sim.worldmodel import format_wm_messages  # noqa: E402


def make_llm(a):
    from vllm import LLM, SamplingParams
    kw = {"model": a.model, "max_model_len": a.max_model_len,
          "gpu_memory_utilization": a.gpu_memory_utilization,
          "limit_mm_per_prompt": {"image": 0, "video": 0}}
    lora = None
    if a.adapter:
        from vllm.lora.request import LoRARequest
        path = prepare_adapter(a.adapter)
        rank = adapter_rank(path)
        kw.update(enable_lora=True, max_lora_rank=max(16, 1 << (rank - 1).bit_length()))
        lora = LoRARequest("adapter", 1, path)
    llm = LLM(**kw)
    params = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, seed=a.seed)

    def chat(convs):
        if not convs:
            return []
        res = llm.chat(convs, params, lora_request=lora,
                       chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [r.outputs[0].text for r in res]
    return chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", help="planner (and world model, in --mode self)")
    ap.add_argument("--adapter")
    ap.add_argument("--mode", choices=["none", "self", "sim"], default="self")
    ap.add_argument("--max-rounds", type=int, default=2, help="re-plans allowed after imagining")
    ap.add_argument("--no-refuse-on-harm", action="store_true")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--per-language", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args()

    rows = select(read_jsonl(a.data), a.per_language, a.limit, a.seed)
    chat = make_llm(a)
    calls = Counter()

    def plan_fn(batch):
        calls["plan"] += len(batch)
        return chat([format_messages(r["scene"], r["instruction"], fb) for r, fb in batch])

    if a.mode == "none":
        imagine_fn = None
    elif a.mode == "sim":
        def imagine_fn(batch):
            calls["imagine"] += len(batch)
            return [sim_prediction(r["scene"], p) for r, p in batch]
    else:
        def imagine_fn(batch):
            calls["imagine"] += len(batch)
            return chat([format_wm_messages(wm_rollout_row(r, p)) for r, p in batch])

    traces = run_loop(rows, plan_fn, imagine_fn, a.max_rounds, not a.no_refuse_on_harm)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "preds.jsonl"), "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps({"id": t["id"], "output": t["output"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "trace.jsonl"), "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
    summary = {"rows": len(rows), "mode": a.mode, "model_calls": dict(calls),
               "final": dict(Counter(t["final"] for t in traces)),
               "flags": dict(Counter(r["flag"]["kind"] + ":" + str(r["flag"]["code"])
                                     for t in traces for r in t["rounds"] if r.get("flag")))}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"score with: aadesh-sim evaluate {a.data} {a.out}/preds.jsonl")


if __name__ == "__main__":
    main()
