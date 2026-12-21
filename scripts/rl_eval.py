"""Mean simulator reward of a model on an RL prompt pool (greedy decoding, vLLM).

    python scripts/rl_eval.py --pool data/v12/rl_val.jsonl --model checkpoints/v12rl/merged \\
        --out results/v12/rl/rl_val.json
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.rewards import record_messages, reward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 0, "video": 0})
    res = llm.chat([record_messages(p) for p in pool], SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens),
                   chat_template_kwargs={"enable_thinking": False})
    by = defaultdict(list)
    for p, r in zip(pool, res):
        by[p["kind"]].append(reward(p, r.outputs[0].text))
    allr = [x for v in by.values() for x in v]
    out = {"mean_reward": round(sum(allr) / len(allr), 4), "n": len(allr),
           "by_kind": {k: round(sum(v) / len(v), 4) for k, v in by.items()}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
