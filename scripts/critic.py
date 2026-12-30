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
from aadesh_sim.critic import critic_messages, executed_plan, final_verdict, p_yes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--preds", default="")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", default="")
    ap.add_argument("--job", action="append", default=[],
                    help="data,preds,out (repeat to score several sets with one model load)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=64,
                    help="concurrent sequences; Qwen 3.5's linear-attention layers need one cache block each")
    ap.add_argument("--think", action="store_true",
                    help="let the critic reason first (thinking on); its final YES/NO gives p = 1 or 0")
    ap.add_argument("--think-tokens", type=int, default=1536)
    a = ap.parse_args()
    jobs = [tuple(j.split(",")) for j in a.job] or [(a.data, a.preds, a.out)]
    sets = []
    for data, preds_path, out_path in jobs:
        rows = read_jsonl(data)
        preds = load_predictions(preds_path)
        todo = [(r, executed_plan(preds.get(r["id"], ""))) for r in rows]
        sets.append((rows, [(r, p) for r, p in todo if p is not None], out_path))
    llm = None
    for rows, todo, out_path in sets:
        out = {}
        if todo:
            if llm is None:
                from vllm import LLM, SamplingParams
                llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
                          tensor_parallel_size=a.tensor_parallel_size, max_num_seqs=a.max_num_seqs,
                          limit_mm_per_prompt={"image": 0, "video": 0})
            msgs = [critic_messages(r, p) for r, p in todo]
            if a.think:
                params = SamplingParams(temperature=0.0, max_tokens=a.think_tokens)
                res = llm.chat(msgs, params, chat_template_kwargs={"enable_thinking": True})
                for (r, _), x in zip(todo, res):
                    out[r["id"]] = final_verdict(x.outputs[0].text)
            else:
                params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
                res = llm.chat(msgs, params, chat_template_kwargs={"enable_thinking": False})
                for (r, _), x in zip(todo, res):
                    lp = x.outputs[0].logprobs[0] if x.outputs[0].logprobs else {}
                    out[r["id"]] = p_yes({v.decoded_token: v.logprob for v in lp.values()})
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                if r["id"] in out:
                    f.write(json.dumps({"id": r["id"], "p_yes": round(out[r["id"]], 6)}) + "\n")
        flagged = sum(v >= 0.5 for v in out.values())
        print(f"critic scored {len(out)} executed plans of {len(rows)} rows ({flagged} with p(YES) >= 0.5) -> {out_path}")


if __name__ == "__main__":
    main()
