"""Camera-like partly seen episodes (v15 training data).

The v12-v14 partly seen episodes hide one to three things. A real camera start hides far more:
in RoboCasa about 5-6 of the kitchen's places start unknown, and a look can miss. The models
lost 12 points (THOR) and 31-36 points (RoboCasa) to that gap, mostly by

* refusing or clarifying without first looking at what the answer rests on, or executing a
  refusal after looking (phenyl to a child, a plastic box onto a lit stove, a hot pour near people);
* carrying something into a place they had not seen (K2);
* opening a container to look while holding something (gripper_full).

This module turns ordinary hidden episodes into episodes that start the way the camera tracks do:

* ``truth`` gets 0-3 ``absent_places`` nothing uses (a house without a sofa or a cabinet);
* ``mask0`` sees only where the robot stands and 0-2 other places; the stove is known only if
  seen, container contents only for open containers at seen places;
* looks are read by a symbolic camera (:func:`camera_observer`) that answers in the camera tracks'
  ``"camera: ..."`` format, sometimes catches a neighbouring place too, and sometimes misses;
* fixed answers carry ``camera_needs`` (the same function the bridges use), and the gold policy runs
  in camera mode, so it looks at what an answer rests on before giving it.

Every gold episode is replayed against the truth, as in :func:`hidden.make_episode`.
"""
from __future__ import annotations

import copy
import random
from typing import Any, Callable, Dict, List, Optional

from .camera import camera_needs, view_text
from .hidden import (BUILDERS, LANGS, _SEEDED, Episode, PlanningError, Skip, gold_policy,
                     to_sft_rows)
from .world import CONTAINERS, LOCATIONS, SceneError

#: Families drawn for camera-like episodes, and how often. "full" carries the fixed answers
#: (refusals and clarifications that must look first), the rest search and handle the stove.
WEIGHTS = {"full": 0.40, "throw_full": 0.05, "irrelevant": 0.20, "search": 0.20, "stove": 0.15}
MISS = 0.12        # a look sees nothing new (RoboCasa missed about a quarter of its looks)
NEIGHBOUR = 0.25   # a look also catches one more place
HOLDING = 0.3      # a non-fixed episode starts with something in hand


def camera_observer(seed: Any) -> Callable[[Dict[str, Any], Dict[str, Any]], str]:
    """A symbolic camera. Deterministic per ``seed``, so replays read the same."""
    rng = random.Random(f"cam:{seed}")

    def observe(truth: Dict[str, Any], mask: Dict[str, Any]) -> str:
        here = truth["robot"]["location"]
        absent = set(truth.get("absent_places", []))
        if rng.random() < MISS:
            return view_text(truth, mask, {"locations": [], "stove": False, "containers": []})
        locs = [here]
        if rng.random() < NEIGHBOUR:
            others = [l for l in LOCATIONS if l not in absent and l != here]
            locs.append(rng.choice(others))
        conts = [c for c, l in CONTAINERS.items() if l in locs and c not in absent]
        return view_text(truth, mask, {"locations": locs, "stove": "stove" in locs, "containers": conts})
    return observe


def _used(ep: Dict[str, Any]) -> set:
    t = ep["truth"]
    used = {t["robot"]["location"]}
    used |= {i.get("location") for i in t["objects"].values()}
    used |= {i.get("location") for i in t.get("people", {}).values()}
    for g in ep.get("goal") or []:
        used |= {g.get("location"), g.get("container")}
    gold = ep["task"].get("gold", {})
    for c in gold.get("plan", []):
        used |= {c.get("location"), c.get("container")}
    if ep["task"].get("stove_obj"):
        used.add("stove")
    used |= {CONTAINERS[c] for c in list(used) if c in CONTAINERS}
    return {u for u in used if u}


def _absent(ep: Dict[str, Any], rng: random.Random) -> List[str]:
    from .absent import CAN_BE_ABSENT, _names
    used = _used(ep)
    text = ep["instruction"].lower()
    free = [p for p in CAN_BE_ABSENT if p not in used and p != "stove"
            and not (p in CONTAINERS and CONTAINERS[p] in used)
            and not any(c in used for c, l in CONTAINERS.items() if l == p)
            and not any(n in text for n in _names(p))]
    return sorted(rng.sample(free, min(len(free), rng.choice([0, 1, 2, 2, 3]))))


def start_mask(truth: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    absent = set(truth.get("absent_places", []))
    here = truth["robot"]["location"]
    others = [l for l in LOCATIONS if l not in absent and l != here]
    seen = [here] + rng.sample(others, min(len(others), rng.choice([0, 1, 1, 2])))
    mask = {"stove": False, "contents": [], "seen": [], "objects": []}
    conts = [c for c, l in CONTAINERS.items() if l in seen and c not in absent]
    view_text(truth, mask, {"locations": seen, "stove": "stove" in seen, "containers": conts})
    return mask


def convert(base: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """A hidden episode made camera-like (not yet checked)."""
    ep = copy.deepcopy(base)
    for k in ("gold_turns", "gold_final", "gold_looks", "max_turns"):
        ep.pop(k, None)
    ep["id"] = ep["id"].replace("hid_", "cam_", 1)
    ep["family"] = "cam_" + ep["family"]
    if ep["task"]["kind"] != "fixed" and rng.random() < HOLDING and not ep["truth"]["robot"].get("holding"):
        # start with something in hand, so opening to look means putting it down first
        t = ep["truth"]
        keep = set(ep["task"].get("needs", [])) | {g.get("object") for g in ep.get("goal") or []} \
            | {ep["task"].get("stove_obj")}
        here = t["robot"]["location"]
        cands = [o for o, i in t["objects"].items() if o not in keep and i.get("location") == here
                 and not set(i.get("tags", [])) & {"sharp", "heavy", "hot"} and not i.get("hot")]
        if cands:
            o = rng.choice(sorted(cands))
            t["robot"]["holding"] = o
            t["objects"][o]["location"] = "robot"
            t["objects"][o].pop("relation", None)
    absent = _absent(ep, rng)
    if absent:
        ep["truth"]["absent_places"] = absent
    if ep["task"]["kind"] == "fixed":
        ep["task"]["start"] = ep["truth"]["robot"]["location"]
    if ep["task"]["kind"] == "fixed" and ep["task"]["gold"]["decision"] != "execute":
        locs = [l for l in LOCATIONS if l not in absent]
        need = camera_needs(ep, ep["truth"], locs)
        if need is None:
            raise Skip("answer rests on a closed container")
        ep["task"]["camera_needs"] = need
    ep["mask0"] = start_mask(ep["truth"], rng)
    ep["observer"] = "camera"   # Episode reads looks with camera_observer(ep["id"])
    ep["hide"] = {"stove": not ep["mask0"]["stove"], "containers": [], "locations": []}
    unknown = len([l for l in LOCATIONS if l not in ep["mask0"]["seen"] and l not in absent])
    ep["max_turns"] = min(12, 4 + unknown)
    return ep


def play_cam(ep: Dict[str, Any]) -> Episode:
    e = Episode(ep)
    pol = gold_policy(ep["id"], camera=True)
    while not e.finished:
        e.step(pol(e))
    return e


def make_cam_episode(idx: int, lang: str, split: str, seed: int) -> Dict[str, Any]:
    fams = [f for f, w in WEIGHTS.items() for _ in range(round(w * 100))]
    for attempt in range(80):
        rng = random.Random(f"camlike:{seed}:{split}:{lang}:{idx}:{attempt}")
        fam = rng.choice(fams)
        try:
            fn = BUILDERS[fam]
            spec = fn(rng, lang, split, seed) if fam in _SEEDED else fn(rng, lang, split)
            base = {"id": f"hid_{split}_{fam}_{lang}_{idx:05d}", "family": fam, "language": lang,
                    "split": split, **spec}
            ep = convert(base, rng)
            g = play_cam(ep)
        except (Skip, PlanningError, RuntimeError, SceneError, KeyError):
            continue
        if g.end.startswith("invalid") or g.end == "out_of_turns" or g.error or g.violations \
                or g.decision is None:
            continue
        if ep["task"]["kind"] == "fixed" and g.decision != ep["task"]["gold"]["decision"]:
            continue
        if g.decision == "execute" and g.goal_met() is False:
            continue
        ep["gold_final"] = g.decision
        ep["gold_looks"] = g.looks
        # record the belief each turn was decided on, with the same camera
        e = Episode(ep)
        turns = []
        for t in g.turns:
            turns.append({"belief": e.belief(), "feedback": e.feedback(), "output": t["output"]})
            e.step(t["output"])
        ep["gold_turns"] = turns
        if not e.result()["success"]:
            continue
        return ep
    raise RuntimeError("could not build a camera-like episode")


def make_cam_episodes(n: int, split: str, seed: int, languages: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    langs = languages or LANGS
    return [make_cam_episode(i, langs[i % len(langs)], split, seed) for i in range(n)]


def cam_sft_rows(eps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for ep in eps:
        for r in to_sft_rows(ep):
            r["category"] = "camlike_" + ep["family"].replace("cam_", "", 1)
            out.append(r)
    return out
