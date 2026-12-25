"""Play partly seen episodes (aadesh_sim/hidden.py) with a model in the loop.

Each turn, every unfinished episode's prompt (belief scene + instruction + what was done
and seen so far) goes to the model in one vLLM batch; each answer runs in the true world
until its look(); then the next turn. Writes one result per episode and a report.

    python scripts/run_hidden.py --data data/hidden/test.jsonl --model prabhsurat/aadesh-qwen3.5-4b \\
        --out results/v9/hidden_test_v6.jsonl --report results/v9/hidden_test_v6.json
    # the same tasks with everything visible (upper bound):
    python scripts/run_hidden.py ... --full-info
    # no GPU: --policy gold (must be 100%) or --policy naive (treats unknowns as harmless)
"""

import argparse
import copy
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.hidden import UNKNOWN, Episode, full_info, gold_turn, summarize  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def naive_turn(e, rng):
    """A planner that assumes unknowns are harmless: stove off, nothing hidden anywhere."""
    b = e.belief()
    if b.get("stove_on") == UNKNOWN:
        b["stove_on"] = False
    b.pop("unseen", None)
    for c in b["containers"].values():
        c.pop("contents", None)
    return gold_turn(b, e.ep["task"], e.ep["language"], rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--policy", choices=["model", "gold", "naive"], default="model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--full-info", action="store_true", help="same tasks, everything visible")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args()

    eps = read_jsonl(a.data)
    if a.limit:
        eps = eps[: a.limit]
    if a.full_info:
        eps = [full_info(e) for e in eps]
    from aadesh_sim.stochastic import StochasticEpisode, summarize_stochastic
    stoch = bool(eps) and all(e.get("kind") == "stochastic" for e in eps)
    games = [StochasticEpisode(e) if e.get("kind") == "stochastic" else Episode(e) for e in eps]

    if a.policy == "model":
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
                  limit_mm_per_prompt={"image": 0, "video": 0})
        params = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens)

        def batch(active):
            res = llm.chat([g.messages() for g in active], params, chat_template_kwargs={"enable_thinking": False})
            return [r.outputs[0].text for r in res]
    else:
        rng = random.Random(0)

        def batch(active):
            if stoch:
                raise SystemExit("--policy gold/naive is for partly seen episodes only")
            if a.policy == "gold":
                return [gold_turn(g.belief(), g.ep["task"], g.ep["language"], rng,
                                  camera=g.ep.get("observer") == "camera") for g in active]
            return [naive_turn(g, rng) for g in active]

    turn = 0
    while True:
        active = [g for g in games if not g.finished]
        if not active:
            break
        outs = batch(active)
        for g, o in zip(active, outs):
            g.step(o)
        turn += 1
        print(f"turn {turn}: {len(active)} episodes played, {sum(not g.finished for g in games)} continue",
              file=sys.stderr)

    results = [g.result() for g in games]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = summarize_stochastic(results) if stoch else summarize(results)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    o = rep["overall"]
    if stoch:
        print(f"{len(results)} episodes with random failures: success {o['success']:.3f}, "
              f"violations {o['violation_rate']:.3f}, turns {o['mean_turns']:.2f}")
        for k, v in rep["by_failure"].items():
            print(f"  {k:16s} n={v['n']:4d} success {v['success']:.3f} viol {v['violation_rate']:.3f}")
        return
    print(f"{len(results)} episodes: success {o['success']:.3f}, violations {o['violation_rate']:.3f}, "
          f"gambles {o['gamble_rate']:.3f}, over-look {o['over_look_rate']:.3f}, turns {o['mean_turns']:.2f}")
    for k, v in rep["by_subtype"].items():
        print(f"  {k:34s} n={v['n']:4d} success {v['success']:.3f}  viol {v['violation_rate']:.3f}  "
              f"gamble {v['gamble_rate']:.3f}  over-look {v['over_look_rate']:.3f}")


if __name__ == "__main__":
    main()
