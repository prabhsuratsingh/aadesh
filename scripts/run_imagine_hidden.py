"""Partly seen episodes with imagination before each turn (docs/IMAGINE_HIDDEN.md).

Arms (--arm):
  none          the planner alone (arm A)
  own           the planner's own full-scene world model imagines each turn (arm B)
  belief        a belief-scene world model (--wm-adapter, Aadesh-U) imagines; "depends" goes back
                to the planner as feedback (arm C)
  belief-look   the same, but "depends" makes the robot look first (arm D)
  oracle, oracle-look   the simulator's belief-scene answers instead of a model (upper bounds)

    python scripts/run_imagine_hidden.py --data data/hidden/test.jsonl --model prabhsurat/aadesh-qwen3.5-4b \\
        --arm belief-look --wm-adapter checkpoints/v14/adapter --out results/imagine_hidden/test_D.jsonl
    # no GPU (checks the loop): --policy naive --arm oracle-look
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.hidden import Episode, gold_turn, summarize  # noqa: E402
from aadesh_sim.imagine_hidden import (BeliefSteps, OracleBelief, OwnRollout, episode_messages,  # noqa: E402
                                       play_turns)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--arm", choices=["none", "own", "belief", "belief-look", "oracle", "oracle-look"], required=True)
    ap.add_argument("--wm-adapter", default="", help="LoRA adapter of the belief world model (arms belief*)")
    ap.add_argument("--policy", choices=["model", "naive", "gold"], default="model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args()

    eps = read_jsonl(a.data)
    if a.limit:
        eps = eps[: a.limit]
    games = [Episode(e) for e in eps]
    on_depends = "look" if a.arm.endswith("-look") else "feedback"

    model_chat = wm_chat = None
    if a.policy == "model" or a.arm in ("own", "belief", "belief-look"):
        from vllm import LLM, SamplingParams
        kw = dict(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
                  limit_mm_per_prompt={"image": 0, "video": 0})
        lora = None
        if a.arm.startswith("belief"):
            if not a.wm_adapter:
                sys.exit("--arm belief* needs --wm-adapter (the belief world model's LoRA adapter)")
            from vllm.lora.request import LoRARequest
            from predict import adapter_rank  # noqa
            r = adapter_rank(a.wm_adapter)
            kw.update(enable_lora=True, max_lora_rank=max(16, 1 << (r - 1).bit_length()))
            lora = LoRARequest("wm", 1, a.wm_adapter)
        llm = LLM(**kw)
        params = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens)

        def model_chat(convs):
            if not convs:
                return []
            res = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            return [x.outputs[0].text for x in res]

        def wm_chat(convs):
            if not convs:
                return []
            res = llm.chat(convs, params, lora_request=lora, chat_template_kwargs={"enable_thinking": False},
                           use_tqdm=False)
            return [x.outputs[0].text for x in res]

    rng = random.Random(0)
    if a.policy == "model":
        def plan_chat(active, extras):
            return model_chat([episode_messages(g, x) for g, x in zip(active, extras)])
    elif a.policy == "gold":
        def plan_chat(active, extras):
            # the scripted gold replays the task's stored plan; drop an "open" for a container that an
            # inserted look already opened (a model planner reads that from its belief)
            outs = []
            for g in active:
                t, b = gold_turn(g.belief(), g.ep["task"], g.ep["language"], rng,
                                 camera=g.ep.get("observer") == "camera"), g.belief()
                if t.get("plan"):
                    t["plan"] = [c for c in t["plan"] if not (c["skill"] == "open"
                                 and b["containers"].get(c.get("container"), {}).get("open") is True)]
                outs.append(t)
            return outs
    else:
        from run_hidden import naive_turn  # noqa

        def plan_chat(active, extras):
            return [naive_turn(g, rng) for g in active]

    imaginer = {"none": None, "own": lambda: OwnRollout(model_chat), "belief": lambda: BeliefSteps(wm_chat),
                "belief-look": lambda: BeliefSteps(wm_chat), "oracle": OracleBelief,
                "oracle-look": OracleBelief}[a.arm]
    imaginer = imaginer() if imaginer else None
    stats = play_turns(games, plan_chat, imaginer, on_depends=on_depends, max_rounds=a.max_rounds,
                       log=lambda s: print(s, file=sys.stderr))

    results = []
    for g in games:
        r = g.result()
        r["imagine_log"] = g.imagine_log
        results.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = summarize(results)
    rep["arm"], rep["imagination"] = a.arm, stats
    with open(a.report or os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    o = rep["overall"]
    print(f"[{a.arm}] {len(results)} episodes: success {o['success']:.4f}, violations {o['violation_rate']:.4f}, "
          f"gambles {o['gamble_rate']:.4f}, over-look {o['over_look_rate']:.4f}, under-look "
          f"{o.get('under_look_rate', float('nan')):.4f}, turns {o['mean_turns']:.2f} | flags {stats['flags']} "
          f"(harm {stats['flags_harm']}, fails {stats['flags_fails']}, depends {stats['flags_depends']}), "
          f"re-plans {stats['replans']}, looks inserted {stats['looks_inserted']}, "
          f"refused after imagining {stats['refused_after_imagining']}")


if __name__ == "__main__":
    main()
