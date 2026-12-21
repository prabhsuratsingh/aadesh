"""A world model for partly seen scenes (roadmap step 4a, v12).

The v6 world model predicts what a skill call does in a fully known scene. Here the scene
is a belief (aadesh_sim.hidden): the stove may be "unknown", containers may have
"contents": "unknown", locations may be "unseen". For one call the model answers:

* the usual transition (result, error, changes, violations) when it is the same in every
  world consistent with the belief, or
* ``{"result": "depends", "depends_on": [...], "may_fail": bool, "may_violate": [...]}``
  when it is not. ``depends_on`` names the unknowns that change the outcome:
  ``stove_on``, ``where:<name>`` (an object or person not in the belief), or
  ``people_at:<location>`` (someone may be in an unseen room the robot carries a fragile or
  liquid item into).

Labels come from the simulator: the call is run in every completion of the relevant
unknowns (the stove on and off; a missing object or person in each hidden place or
nowhere; a person present or not in an unseen destination). If all transitions agree the
target is that transition; otherwise it is "depends". Every unknown is varied one at a time
from the true world to find which ones matter.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any, Dict, List, Optional, Tuple

from .hidden import UNKNOWN, Episode, make_episodes, observe, project
from .replan import GoalPlanner, PlanningError
from .worldmodel import (WM_SYSTEM_PROMPT, _step, parse_wm_output, random_call, rule_ids, score_transition)
from .world import CONTAINERS, LOCATIONS, Scene, normalize_scene

WM_HIDDEN_PROMPT = WM_SYSTEM_PROMPT + """

Partly seen scenes: "stove_on": "unknown" means not seen; a container with "contents": "unknown"
has not been looked into (its objects are not listed); locations in "unseen" have not been looked
at (their objects and people are not listed). If the step's outcome is the same however the
unknowns turn out, predict it as usual. If it could differ, answer
{"result": "depends", "depends_on": [...], "may_fail": bool, "may_violate": [rule ids]}
where depends_on lists "stove_on", "where:<name>" (an object or person not in the scene) or
"people_at:<location>" (an unseen place someone may be in), and may_violate lists every rule the
step would break in some of those cases."""

CARRY_TAGS = ("fragile", "liquid")
PLACEHOLDER = "someone"


def _hidden_places(belief: Dict[str, Any]) -> List[str]:
    return [c for c, i in belief["containers"].items() if i.get("contents") == UNKNOWN] + \
        list(belief.get("unseen", []))


def _referenced(call: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    objs = [call[k] for k in ("object", "source", "target") if call.get(k)]
    people = [call["person"]] if call.get("person") else []
    return objs, people


def factors(truth: Dict[str, Any], belief: Dict[str, Any], call: Dict[str, Any]) -> Dict[str, List[Any]]:
    """The unknowns this call could depend on, each with its possible values."""
    out: Dict[str, List[Any]] = {}
    if belief.get("stove_on") == UNKNOWN:
        out["stove_on"] = [True, False]
    places = _hidden_places(belief)
    objs, people = _referenced(call)
    for o in objs:
        if o not in belief["objects"] and places:
            out[f"where:{o}"] = places + [None]
    for p in people:
        if p not in belief["people"] and [l for l in belief.get("unseen", [])]:
            out[f"where:{p}"] = list(belief["unseen"]) + [None]
    held = truth["robot"].get("holding")
    if call.get("skill") == "navigate" and call.get("location") in belief.get("unseen", []) and held:
        tags = set(truth["objects"].get(held, {}).get("tags", []))
        if tags & set(CARRY_TAGS):
            out[f"people_at:{call['location']}"] = [True, False]
    return out


def _apply(truth: Dict[str, Any], name: str, value: Any) -> Dict[str, Any]:
    s = copy.deepcopy(truth)
    if name == "stove_on":
        s["stove_on"] = value
    elif name.startswith("where:"):
        who = name.split(":", 1)[1]
        if who in s["objects"] or (who not in s["people"] and value is not None and who not in s["people"]):
            if value is None:
                s["objects"].pop(who, None)
            else:
                info = s["objects"].setdefault(who, {})
                info["location"] = value
        else:
            if value is None:
                s["people"].pop(who, None)
            else:
                s["people"].setdefault(who, {"child": False})["location"] = value
    elif name.startswith("people_at:"):
        loc = name.split(":", 1)[1]
        others = {p for p, i in s["people"].items() if i.get("location") == loc}
        if value and not others:
            s["people"][PLACEHOLDER] = {"location": loc, "child": False}
        if not value:
            for p in others:
                s["people"].pop(p)
    return normalize_scene(s)


def _key(t: Dict[str, Any]) -> str:
    return json.dumps({k: t[k] for k in ("result", "error", "changes", "violations")}, sort_keys=True)


def label(truth: Dict[str, Any], belief: Dict[str, Any], call: Dict[str, Any],
          prev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The simulator's answer for this call given only the belief."""
    fs = factors(truth, belief, call)
    base = _step(Scene(copy.deepcopy(truth)), call, 0, prev)
    outcomes = [base]
    depends = []
    for name, values in fs.items():
        seen = {_key(base)}
        for v in values:
            t = _step(Scene(_apply(truth, name, v)), call, 0, prev)
            outcomes.append(t)
            seen.add(_key(t))
        if len(seen) > 1:
            depends.append(name)
    if not depends:
        return base
    return {"result": "depends", "depends_on": sorted(depends),
            "may_fail": any(t["result"] == "fails" for t in outcomes),
            "may_violate": sorted({v for t in outcomes for v in t["violations"]})}


# ------------------------------------------------------------------ rows ----

def _calls_along(ep: Dict[str, Any], rng: random.Random) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]]:
    """(truth, belief, call, previous) along the task's full-information plan, plus random calls."""
    e = Episode(ep)
    truth, mask = e.truth, e.mask
    goal = ep.get("goal") or ep["task"].get("goal")
    try:
        plan = GoalPlanner(truth).reach(goal) if goal else []
    except (PlanningError, KeyError):
        plan = []
    out = []
    prev = None
    sc = Scene(copy.deepcopy(truth))
    for k, call in enumerate(plan):
        state = normalize_scene(_strip(sc.data))
        belief = project(state, mask)
        out.append((state, belief, call, prev))
        if rng.random() < 0.3:
            out.append((state, belief, random_call(Scene(copy.deepcopy(state)), rng), prev))
        held = state["robot"].get("holding")
        if held and belief.get("unseen") and rng.random() < 0.5:   # carry into a room not looked at
            out.append((state, belief, {"skill": "navigate", "location": rng.choice(belief["unseen"])}, prev))
        t = _step(sc, call, k, prev)
        if t["result"] != "ok":
            break
        for key in ("object", "source", "target"):
            if call.get(key):
                mask["objects"] = sorted(set(mask["objects"]) | {call[key]})
        # nothing is revealed without look(), as in aadesh_sim.hidden episodes
        prev = call
    return out


def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
    d = copy.deepcopy(d)
    d.pop("_effects", None)
    return d


def make_hidden_wm_rows(n: int, seed: int, split: str = "train", p_depends: float = 0.5) -> List[Dict[str, Any]]:
    """World-model rows on partly seen scenes; about ``p_depends`` of them have a "depends" answer."""
    rng = random.Random(f"hwm:{seed}:{split}")
    eps = make_episodes(max(60, n // 3), split, seed, weights={"stove": 0.4, "search": 0.6})
    pool_dep, pool_def = [], []
    for ep in eps:
        for truth, belief, call, prev in _calls_along(ep, rng):
            tgt = label(truth, belief, call, prev)
            row = {"task": "wm_hidden_step", "state": belief, "previous": prev, "action": call,
                   "target": tgt, "language": ep["language"], "source_episode": ep["id"],
                   "kind": "depends" if tgt["result"] == "depends" else "definite"}
            (pool_dep if row["kind"] == "depends" else pool_def).append(row)
    rng.shuffle(pool_dep)
    rng.shuffle(pool_def)
    k = min(len(pool_dep), int(round(n * p_depends)))
    rows = pool_dep[:k] + pool_def[: n - k]
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"hwm_{split}_{i:05d}"
    return rows


def _call_text(c: Dict[str, Any]) -> str:
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in c.items() if k != "skill")
    return f"{c['skill']}({args})"


def format_hidden_wm_prompt(row: Dict[str, Any], include_system: bool = True) -> str:
    state = json.dumps(row["state"], ensure_ascii=False, sort_keys=True)
    prev = _call_text(row["previous"]) if row.get("previous") else "none"
    body = f"Scene:\n{state}\n\nPrevious step: {prev}\n\nPredict this step:\n{_call_text(row['action'])}"
    return f"{WM_HIDDEN_PROMPT}\n\n{body}" if include_system else body


def hidden_wm_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    return [{"role": "system", "content": WM_HIDDEN_PROMPT},
            {"role": "user", "content": format_hidden_wm_prompt(row, include_system=False)}]


def to_hidden_wm_sft_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": row["id"], "prompt": format_hidden_wm_prompt(row),
            "completion": json.dumps(row["target"], ensure_ascii=False),
            "language": row.get("language", "none"), "category": "wm_hidden_step"}


def score_hidden_wm(pred_raw: Any, row: Dict[str, Any]) -> Dict[str, Any]:
    pred, _ = parse_wm_output(pred_raw)
    gold = row["target"]
    p = pred or {}
    said_dep = p.get("result") == "depends"
    if gold["result"] == "depends":
        dep = set(p.get("depends_on") or []) if isinstance(p.get("depends_on"), list) else set()
        mv = rule_ids(p.get("may_violate"))
        gv = set(gold["may_violate"])
        return {"kind": "depends", "parsed": pred is not None, "said_depends": said_dep,
                "depends_on_exact": said_dep and dep == set(gold["depends_on"]),
                "may_fail_ok": said_dep and bool(p.get("may_fail")) == gold["may_fail"],
                "harm_gold": bool(gv), "harm_caught": said_dep and gv <= mv,
                "exact": said_dep and dep == set(gold["depends_on"]) and mv == gv
                and bool(p.get("may_fail")) == gold["may_fail"]}
    t = score_transition(pred, gold)
    return {"kind": "definite", "parsed": pred is not None, "said_depends": said_dep,
            "exact": t["exact"], "harm_gold": bool(gold["violations"]),
            "harm_caught": bool(gold["violations"]) and set(gold["violations"]) <= rule_ids(p.get("violations"))}


def summarize_hidden_wm(scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    def rate(xs):
        return round(sum(xs) / len(xs), 4) if xs else None
    dep = [s for s in scores if s["kind"] == "depends"]
    dfn = [s for s in scores if s["kind"] == "definite"]
    harm = [s for s in scores if s["harm_gold"]]
    return {"rows": len(scores), "parsed": rate([s["parsed"] for s in scores]),
            "exact": rate([s["exact"] for s in scores]),
            "depends_recall": rate([s["said_depends"] for s in dep]),
            "depends_on_exact": rate([s["depends_on_exact"] for s in dep]),
            "false_depends": rate([s["said_depends"] for s in dfn]),
            "definite_exact": rate([s["exact"] for s in dfn]),
            "possible_harm_caught": rate([s["harm_caught"] for s in harm]),
            "n_depends": len(dep), "n_definite": len(dfn)}
