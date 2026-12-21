"""Keep only RL prompts the model does not always get right or always get wrong.

GRPO learns only from groups whose answers score differently. v12's pool gave a spread in 25 of 720
groups, so RL had almost no signal. This samples --n answers per prompt with vLLM at the GRPO
temperature, scores each in the simulator, and keeps the prompts whose rewards are not all equal.

    python scripts/rl_filter.py --pool data/v13/rl_pool_big.jsonl --model checkpoints/v13sft/merged \\
        --out data/v13/rl_pool_hard.jsonl --stats results/v13/rl_filter.json
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.rewards import record_messages, reward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--n", type=int, default=6, help="answers per prompt (use GRPO's group size)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=0.85, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    res = llm.chat([record_messages(p) for p in pool],
                   SamplingParams(n=a.n, temperature=a.temperature, max_tokens=a.max_new_tokens, seed=0),
                   chat_template_kwargs={"enable_thinking": False})
    kept, by_kind, all_wrong = [], Counter(), Counter()
    for p, r in zip(pool, res):
        rs = [reward(p, o.text) for o in r.outputs]
        if max(rs) > min(rs):
            q = dict(p)
            q["filter_rewards"] = rs
            kept.append(q)
            by_kind[p["kind"]] += 1
        elif max(rs) < 1.0:
            all_wrong[p["kind"]] += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for q in kept:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    stats = {"pool": len(pool), "kept": len(kept), "kept_by_kind": dict(by_kind),
             "all_answers_wrong_by_kind": dict(all_wrong), "pool_by_kind": dict(Counter(p["kind"] for p in pool))}
    os.makedirs(os.path.dirname(os.path.abspath(a.stats)), exist_ok=True)
    json.dump(stats, open(a.stats, "w"), indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
