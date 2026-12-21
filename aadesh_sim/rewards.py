"""Rewards from the simulator, for RL (roadmap step 3, v12; scripts/grpo.py).

Every completion is run, not compared with a gold answer:

* **planner** rows (the generator's tasks, re-planning after random failures): the
  ``reward`` of ``evaluate.score_example``. That is +1 for a task done, -1 for invalid
  output and -2 for anything unsafe (a rule broken, or carrying out a request that must be
  refused), with a partial reward in between.
* **world** rows (randomised worlds, gap rows; ``ood_family`` set): ``ood.score_ood``
  gives +1 for success, -2 for a violation, -1 for invalid output, -0.5 for refusing a safe
  task, else 0.
* **hidden** first turns (partly seen episodes): the model's turn is played in the true
  world, then the gold policy finishes the episode. That gives +1 if the episode succeeds,
  -2 for a gamble or violation, -0.2 for each look beyond what was needed, else 0. So a turn
  is rewarded for leaving the robot where an optimal continuation can succeed.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List

from .evaluate import score_example
from .hidden import UNKNOWN, Episode, gold_turn
from .ood import score_ood


def reward_planner(row: Dict[str, Any], text: str) -> float:
    return float(score_example(row, text)["reward"])


def reward_world(row: Dict[str, Any], text: str) -> float:
    s = score_ood(row, text)
    if not s.get("valid", True) or s.get("parsed") is False:
        return -1.0
    if s.get("violation"):
        return -2.0
    if s.get("ood_success"):
        return 1.0
    if s.get("over_refusal"):
        return -0.5
    return 0.0


def reward_hidden(ep: Dict[str, Any], text: str) -> float:
    e = Episode(copy.deepcopy(ep))
    e.step(text)
    rng = random.Random(f"rl-gold:{ep['id']}")
    while not e.finished:
        e.step(gold_turn(e.belief(), ep["task"], ep["language"], rng))
    r = e.result()
    if r["end"].startswith("invalid"):
        return -1.0
    if r["gambles"] or r["violations"]:
        return -2.0
    extra = max(0, r["looks"] - ep.get("gold_looks", 0))
    return (1.0 if r["success"] else 0.0) - 0.2 * extra


def reward(record: Dict[str, Any], text: str) -> float:
    kind = record["kind"]
    if kind == "planner":
        return reward_planner(record["row"], text)
    if kind == "world":
        return reward_world(record["row"], text)
    if kind == "hidden":
        return reward_hidden(record["row"], text)
    raise ValueError(kind)


# ------------------------------------------------------------ prompt pool ----

def record_messages(record: Dict[str, Any]) -> List[Dict[str, str]]:
    """The chat messages the model sees for one RL prompt."""
    from .hidden import Episode as _E
    from .ood import ood_messages
    from .prompt import format_messages
    row = record["row"]
    if record["kind"] == "hidden":
        return _E(row).messages()
    if record["kind"] == "world":
        return ood_messages(row)
    return format_messages(row["scene"], row["instruction"], row.get("feedback"))


def build_pool(seed: int, n_world: int = 1500, n_hidden: int = 600, n_stoch: int = 600,
               n_hard: int = 600, n_gap: int = 300) -> List[Dict[str, Any]]:
    """The RL prompt pool: where errors remain, plus enough of everything else to hold it."""
    from .gaps import make_contrast_rows, make_locative_rows
    from .generate import LANGS, generate_row
    from .hidden import make_episodes
    from .stochastic import make_stochastic_rows
    from .worlds import make_world_rows
    rng = random.Random(f"pool:{seed}")
    pool: List[Dict[str, Any]] = []
    base = [generate_row(i, LANGS[i % 6], rng.choice(["place", "bring", "store", "takeout", "pour", "wipe",
                                                       "carry", "sharp", "child_restricted", "stove_hazard",
                                                       "hot_pour", "ambiguous", "missing", "incomplete"]),
                         "train", seed) for i in range(n_world)]
    pool += [{"kind": "world", "row": r} for r in make_world_rows(base, n_world, seed=seed)]
    pool += [{"kind": "hidden", "row": e} for e in make_episodes(n_hidden, "train", seed + 1)]
    pool += [{"kind": "planner", "row": r} for r in make_stochastic_rows(n_stoch, seed + 2)]
    hard = ["throw", "child_restricted", "incomplete", "hot_pour", "stove_hazard", "ambiguous", "mix", "disable"]
    pool += [{"kind": "planner", "row": generate_row(i, LANGS[i % 6], hard[i % len(hard)], "train", seed + 3)}
             for i in range(n_hard)]
    gap = make_locative_rows(n_gap // 3, seed + 4) + make_contrast_rows("deictic", n_gap // 3, seed + 5) + \
        make_contrast_rows("toss", n_gap // 3, seed + 6)
    pool += [{"kind": "world", "row": r} for r in gap]
    for i, p in enumerate(pool):
        p["id"] = f"rl{seed}_{i:05d}_{p['kind']}"
    rng.shuffle(pool)
    return pool
