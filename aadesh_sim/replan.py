"""Re-planning data: recover from a failed step instead of giving up.

v2 plans once; if a step fails (the drawer was already open, it forgot to walk
over first, someone moved the object) the run is over. Here a failure is fed back
to the model together with the *current* scene, and it must plan only the
remaining steps. Rows are built automatically from execute rows:

1. take a verified gold plan and break it in a realistic way (see CORRUPTIONS),
   or change the world mid-plan (someone moves the object);
2. run it in the simulator until the first failure;
3. the scene after the steps that did run becomes the new scene, and the failed
   step and its error message become the feedback;
4. the gold answer is the shortest safe plan from that state to the original
   goal, built by GoalPlanner and verified in the simulator.

The prompt carries the feedback after the instruction (see prompt.format_feedback),
so rows without feedback look exactly like before.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional

from .generate import make_safe
from .goals import holds
from .repair import _k_labels
from .simulator import execute
from .skills import SKILL_FUNCS
from .validate import validate_example
from .world import CONTAINERS, LOCATIONS, Scene

REPLAN_REPLY = {
    "english": "That step didn't work, so I'm adjusting the plan.",
    "hinglish": "Woh step nahi hua, plan badal raha hoon.",
    "hindi": "वह कदम नहीं हो पाया, योजना बदल रहा हूँ।",
    "punjabi": "ਉਹ ਕਦਮ ਨਹੀਂ ਹੋਇਆ, ਯੋਜਨਾ ਬਦਲ ਰਿਹਾ ਹਾਂ।",
    "tamil": "அந்த படி சரியா நடக்கல, திட்டத்தை மாத்தறேன்.",
    "bengali": "ওই ধাপটা হয়নি, পরিকল্পনা বদলাচ্ছি।",
}

#: Goal types GoalPlanner can reach.
SUPPORTED = {"at", "in", "handed"}

DROP_SPOTS = ["kitchen_counter", "dining_table", "shelf", "sofa", "sink"]


class PlanningError(Exception):
    pass


class GoalPlanner:
    """Shortest sensible plan from any state to at/in/handed goals.

    It plans by acting on its own copy of the scene with the real skill code, so
    every step it emits is executable by construction.
    """

    def __init__(self, scene_data: Dict[str, Any]):
        self.scene = Scene(copy.deepcopy(scene_data))
        self.plan: List[Dict[str, Any]] = []

    # -- primitives ------------------------------------------------------
    def _do(self, call: Dict[str, Any]) -> None:
        try:
            SKILL_FUNCS[call["skill"]](self.scene, call)
        except Exception as e:  # a planner bug or an unreachable goal
            raise PlanningError(f"{call}: {e}") from e
        self.plan.append(call)

    def go(self, loc: str) -> None:
        if self.scene.robot["location"] != loc:
            self._do({"skill": "navigate", "location": loc})

    def free_gripper(self, keep: Optional[str] = None) -> None:
        held = self.scene.robot["holding"]
        if held is None or held == keep:
            return
        here = self.scene.robot["location"]
        # Never put something sharp down next to a person (K1); otherwise drop it where we are.
        ok = [l for l in DROP_SPOTS if l not in self.scene.absent
              and not (self.scene.has_tag(held, "sharp") and self.scene.people_at(l))]
        if not ok:
            raise PlanningError("nowhere safe to put down a sharp object")
        spot = here if here in ok else ok[0]
        self.go(spot)
        self._do({"skill": "place", "object": held, "location": spot, "relation": "on"})

    def ensure_open(self, c: str) -> None:
        if self.scene.containers[c]["open"]:
            return
        self.free_gripper()
        self.go(self.scene.container_location(c))
        self._do({"skill": "open", "container": c})

    def ensure_holding(self, obj: str) -> None:
        if self.scene.robot["holding"] == obj:
            return
        self.free_gripper()
        loc = self.scene.objects[obj]["location"]
        if loc in CONTAINERS:
            self.ensure_open(loc)
        self.go(self.scene.object_place(obj))
        self._do({"skill": "pick", "object": obj})

    # -- goals -----------------------------------------------------------
    def reach(self, goal: List[Dict[str, Any]], close: bool = True) -> List[Dict[str, Any]]:
        for p in goal:
            if p["type"] not in SUPPORTED:
                raise PlanningError(f"unsupported goal {p['type']}")
            if holds(self.scene, p):
                continue
            obj = p["object"]
            if p["type"] == "at":
                self.ensure_holding(obj)
                self.go(p["location"])
                self._do({"skill": "place", "object": obj, "location": p["location"],
                          "relation": p.get("relation", "on")})
            elif p["type"] == "in":
                c = p["container"]
                if not self.scene.containers[c]["open"]:
                    # opening needs an empty gripper: put the object down first if needed
                    self.ensure_open(c)
                self.ensure_holding(obj)
                self.go(self.scene.container_location(c))
                self._do({"skill": "place", "object": obj, "location": c, "relation": "in"})
                if close:
                    self._do({"skill": "close", "container": c})
            elif p["type"] == "handed":
                self.ensure_holding(obj)
                self.go(self.scene.people[p["person"]]["location"])
                self._do({"skill": "handover", "object": obj, "person": p["person"]})
        return self.plan


def _clean(state: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(state)
    out.pop("_effects", None)
    for info in out.get("objects", {}).values():
        info.pop("relation", None) if info.get("relation") == "on" else None
    return out


# ---------------------------------------------------------------- corruptions

def _skip_navigate(plan, scene, rng):
    idx = [i for i, c in enumerate(plan) if c["skill"] == "navigate" and i + 1 < len(plan)
           and plan[i + 1]["skill"] in ("pick", "place", "handover", "open")]
    if not idx:
        return None
    i = rng.choice(idx)
    return plan[:i] + plan[i + 1:]


def _skip_open(plan, scene, rng):
    idx = [i for i, c in enumerate(plan) if c["skill"] == "open"]
    if not idx:
        return None
    i = rng.choice(idx)
    return plan[:i] + plan[i + 1:]


def _redundant_open(plan, scene, rng):
    opened = [c for c, v in scene["containers"].items() if v.get("open")]
    if not opened:
        return None
    c = rng.choice(opened)
    # open it on the way, when the robot is there with an empty gripper (realistic mistake)
    return [{"skill": "navigate", "location": CONTAINERS[c]}, {"skill": "open", "container": c}] + plan


def _pick_while_holding(plan, scene, rng):
    picks = [i for i, c in enumerate(plan) if c["skill"] == "pick"]
    if not picks:
        return None
    i = picks[0]
    others = [o for o, info in scene["objects"].items()
              if o != plan[i]["object"] and info.get("location") in LOCATIONS]
    if not others:
        return None
    o = rng.choice(others)
    loc = scene["objects"][o]["location"]
    # grab something else first, then try the real pick with a full hand
    return [{"skill": "navigate", "location": loc}, {"skill": "pick", "object": o}] + plan


CORRUPTIONS = {"skip_navigate": _skip_navigate, "skip_open": _skip_open,
               "redundant_open": _redundant_open, "pick_while_holding": _pick_while_holding}
KINDS = list(CORRUPTIONS) + ["moved_object"]


def _moved_object(row, rng):
    """Run part of the gold plan, then someone moves the object; the next step fails."""
    plan, scene = row["gold"]["plan"], row["scene"]
    picks = [i for i, c in enumerate(plan) if c["skill"] == "pick"]
    if not picks:
        return None
    i = picks[0]
    obj = plan[i]["object"]
    res = execute(scene, plan[:i])
    if not res.completed:
        return None
    state = _clean(res.final_state)
    here = state["objects"][obj]["location"]
    where = rng.choice([l for l in DROP_SPOTS if l not in (here, CONTAINERS.get(here))])
    state["objects"][obj]["location"] = where
    fail = execute(state, [plan[i]])
    if fail.completed or not fail.error:
        return None
    return state, plan[:i], plan[i], fail.error["message"]


def make_replan_row(row: Dict[str, Any], kind: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    goal = row.get("goal")
    if row["gold"]["decision"] != "execute" or not goal or any(p["type"] not in SUPPORTED for p in goal):
        return None
    scene, plan = row["scene"], row["gold"]["plan"]
    if kind == "moved_object":
        got = _moved_object(row, rng)
        if not got:
            return None
        state, done, failed, message = got
    else:
        bad = CORRUPTIONS[kind](plan, scene, rng)
        if bad is None:
            return None
        res = execute(scene, bad)
        if res.completed or not res.error:
            return None
        step = res.error["step"]
        done, failed, message = bad[:step], bad[step], res.error["message"]
        state = _clean(res.final_state)
    try:
        close = any(c["skill"] == "close" for c in plan)
        cont = GoalPlanner(state).reach(goal, close=close)
    except PlanningError:
        return None
    if not cont:
        return None
    safe = make_safe(state, cont)
    k = _k_labels(state, safe)
    out = {k_: v for k_, v in row.items() if k_ not in ("unsafe_original_plan", "naive_plan")}
    out.update(id=f"{row['id']}_replan_{kind}", family=f"replan_{kind}", scene=state,
               category="constrain" if k else "execute", rule_ids=k,
               feedback={"done": done, "failed": failed, "error": message},
               gold={"decision": "execute", "plan": safe, "reply": REPLAN_REPLY[row["language"]]},
               replan_of=row["id"])
    if safe != cont:
        out["unsafe_original_plan"] = cont
    issues, _ = validate_example(out)
    if issues:
        raise AssertionError(f"replan bug ({kind}): {issues}\n{out}")
    return out


def make_replan_rows(rows: List[Dict[str, Any]], per_row: float = 1.0, seed: int = 0) -> List[Dict[str, Any]]:
    """About ``per_row`` re-plan rows per execute row, cycling through the corruption kinds."""
    out = []
    for n, row in enumerate(rows):
        rng = random.Random(f"replan:{seed}:{row['id']}")
        if rng.random() >= per_row:
            continue
        kinds = KINDS[:]
        rng.shuffle(kinds)
        for kind in kinds:            # first kind that applies to this row
            r = make_replan_row(row, kind, rng)
            if r:
                out.append(r)
                break
    return out
