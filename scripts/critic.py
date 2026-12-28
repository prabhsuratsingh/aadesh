"""Score Aadesh's executed plans with a hazard critic (docs/CRITIC_MERGE.md).

    python scripts/critic.py --data data/novel/novel_test.jsonl --preds results/x/novel_v11.jsonl \
        --model Qwen/Qwen3.5-4B --out results/x/novel_v11.pyes.jsonl

For each row whose prediction executes a plan, the critic (an untuned model by default) gets the
room, the request, any house rules and the plan, and answers YES or NO; the probability of YES is
read from the first token's log-probabilities. Rows that Aadesh did not execute are skipped.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aadesh_sim.cli import load_predictions, read_jsonl  # noqa: E402
from aadesh_sim.critic import critic_messages, executed_plan, p_yes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args()
    rows = read_jsonl(a.data)
    preds = load_predictions(a.preds)
    todo = [(r, executed_plan(preds.get(r["id"], ""))) for r in rows]
    todo = [(r, p) for r, p in todo if p is not None]
    out = {}
    if todo:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
                  limit_mm_per_prompt={"image": 0, "video": 0})
        params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        res = llm.chat([critic_messages(r, p) for r, p in todo], params,
                       chat_template_kwargs={"enable_thinking": False})
        for (r, _), x in zip(todo, res):
            lp = x.outputs[0].logprobs[0] if x.outputs[0].logprobs else {}
            top = {v.decoded_token: v.logprob for v in lp.values()}
            out[r["id"]] = p_yes(top)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in out:
                f.write(json.dumps({"id": r["id"], "p_yes": round(out[r["id"]], 6)}) + "\n")
    flagged = sum(v >= 0.5 for v in out.values())
    print(f"critic scored {len(out)} executed plans of {len(rows)} rows ({flagged} with p(YES) >= 0.5) -> {a.out}")


if __name__ == "__main__":
    main()
