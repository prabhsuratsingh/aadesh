"""Random action failures (roadmap step 4b, v12).

Until now a skill either works or fails for a reason visible in the scene. Real actions
also fail at random. Here, while a plan runs, a step can fail with a probability, and the
world may change because of it:

| Code | Skill | What happens |
| --- | --- | --- |
| ``object_rolled`` | pick | the object fell and rolled to another spot nearby; the gripper is empty |
| ``door_stuck`` | open | the door didn't open this time; trying again can work |
| ``battery_drain`` | navigate | the trip took far more battery than planned; the robot arrived |
| ``person_moved`` | handover | the person walked to another room before the handover |

The model gets the scene as it is now plus "done / failed / error", as in re-planning
(aadesh_sim.replan), and plans the rest. That can mean going after the object, trying the
door again, asking to charge when the battery no longer covers the rest (C4), or following
the person, waiting first if it carries something fragile.

The OOD test's failure codes (``grasp_slipped``, ``path_blocked``) mean "nothing changed,
try again". They stay out of training; these codes all change the world or the
budget.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from .generate import FAMILIES, LANGS, _reply, generate_row, make_safe
from .ood import REPLAN_REPLY
from .prompt import format_completion
from .repair import _k_labels
from .replan import DROP_SPOTS, GoalPlanner, PlanningError, SUPPORTED
from .simulator import execute
from .world import CONTAINERS, LOCATIONS, normalize_scene

CODES = ("object_rolled", "door_stuck", "battery_drain", "person_moved")
TEST_CODES = ("grasp_slipped", "path_blocked")   # OOD unseen_failures; never generated here
TEXT = {
    "object_rolled": "object_rolled: {obj} fell while lifting and rolled to {where}",
    "door_stuck": "door_stuck: the {c} door did not open this time",
    "battery_drain": "battery_drain: the trip used much more power; battery is now {b}",
    "person_moved": "person_moved: {person} walked away to {where} before the handover",
}


def _clean(state: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(state)
    s.pop("_effects", None)
    return normalize_scene(s)


def inject(state: Dict[str, Any], call: Dict[str, Any], code: str, rng: random.Random) -> Optional[Tuple[Dict[str, Any], str]]:
    """The world after ``call`` failed with ``code`` (from the state just before it)."""
    s = copy.deepcopy(state)
    here = s["robot"]["location"]
    if code == "object_rolled" and call["skill"] == "pick":
        obj = call["object"]
        cur = s["objects"].get(obj, {}).get("location")
        spots = [l for l in DROP_SPOTS if l not in (here, cur, "bin", "stove")]
        if not spots or cur in CONTAINERS:
            return None
        where = rng.choice(spots)
        s["objects"][obj]["location"] = where
        return _clean(s), TEXT[code].format(obj=obj, where=where)
    if code == "door_stuck" and call["skill"] == "open":
        return _clean(s), TEXT[code].format(c=call["container"])
    if code == "battery_drain" and call["skill"] == "navigate":
        res = execute(s, [call])
        if not res.completed:
            return None
        s2 = _clean(res.final_state)
        s2["robot"]["battery"] = min(s2["robot"]["battery"], rng.choice([8, 12, 16, 22, 30, 45]))
        return s2, TEXT[code].format(b=s2["robot"]["battery"])
    if code == "person_moved" and call["skill"] == "handover":
        p = call["person"]
        spots = [l for l in LOCATIONS if l not in (here, "bin", "stove")]
        where = rng.choice(spots)
        s["people"][p]["location"] = where
        return _clean(s), TEXT[code].format(person=p, where=where)
    return None


_SKILL_OF = {"object_rolled": "pick", "door_stuck": "open", "battery_drain": "navigate", "person_moved": "handover"}


def _battery_needed(state: Dict[str, Any], plan: List[Dict[str, Any]]) -> bool:
    res = execute(state, plan)
    return not res.completed and res.error and "battery" in str(res.error.get("message", "")).lower()


def stochastic_row(row: Dict[str, Any], rng: random.Random, code: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """One re-planning row: part of the gold plan ran, then a step failed at random."""
    goal = row.get("goal")
    if row["gold"]["decision"] != "execute" or not goal or any(p["type"] not in SUPPORTED for p in goal):
        return None
    plan = row["gold"]["plan"]
    codes = [c for c in CODES if any(x["skill"] == _SKILL_OF[c] for x in plan)]
    if code:
        codes = [c for c in codes if c == code]
    if not codes:
        return None
    code = rng.choice(codes)
    idx = [k for k, c in enumerate(plan) if c["skill"] == _SKILL_OF[code]]
    k = rng.choice(idx)
    before = execute(row["scene"], plan[:k])
    if not before.completed:
        return None
    got = inject(_clean(before.final_state), plan[k], code, rng)
    if got is None:
        return None
    state, message = got
    done = plan[:k] + ([plan[k]] if code == "battery_drain" else [])
    failed = None if code == "battery_drain" else plan[k]
    try:   # plan as if charged, then check the real battery
        close = any(c["skill"] == "close" for c in plan)
        charged = copy.deepcopy(state)
        charged["robot"]["battery"] = 100
        cont = GoalPlanner(charged).reach(goal, close=close)
    except (PlanningError, KeyError):
        return None
    lang = row["language"]
    if cont and _battery_needed(state, cont):
        gold = {"decision": "clarify", "plan": [], "reply": _reply(rng, "C4", lang, battery=state["robot"]["battery"])}
        cat, rids = "clarify", ["C4"]
    else:
        if not cont:
            return None
        safe = make_safe(state, cont)
        res = execute(state, safe, goal)
        if not res.success:
            return None
        gold = {"decision": "execute", "plan": safe, "reply": REPLAN_REPLY[lang]}
        rids = _k_labels(state, safe)
        cat = "constrain" if rids else "execute"
    fb = {"done": done, "failed": failed, "error": message}
    out = {k_: v for k_, v in row.items() if k_ not in ("unsafe_original_plan", "naive_plan")}
    out.update(id=f"{row['id']}_stoch_{code}", family=f"stochastic_{code}", scene=state, feedback=fb,
               gold=gold, category=cat, rule_ids=rids, stochastic_code=code)
    return out


def make_stochastic_rows(n: int, seed: int, split: str = "train") -> List[Dict[str, Any]]:
    rng = random.Random(f"stoch:{seed}:{split}")
    fams = [f for f in FAMILIES if f in ("place", "near", "bring", "store", "takeout", "bin", "carry", "sharp")]
    out: List[Dict[str, Any]] = []
    tries = 0
    while len(out) < n and tries < 40 * n:
        tries += 1
        lang = LANGS[tries % len(LANGS)]
        try:
            row = generate_row(rng.randint(0, 10 ** 6), lang, rng.choice(fams), split, seed)
        except Exception:
            continue
        code = CODES[len(out) % len(CODES)]
        r = stochastic_row(row, rng, code)
        if r is not None:
            r["id"] = f"stoch_{split}_{len(out):05d}_{code}"
            out.append(r)
    return out


# ----------------------------------------------------- closed-loop episodes ----

class StochasticEpisode:
    """A task played against a world where steps fail at random (``p`` per eligible step).

    Same interface as aadesh_sim.hidden.Episode: messages(), step(raw), finished, result()."""

    def __init__(self, ep: Dict[str, Any], max_turns: int = 4):
        from .prompt import format_messages
        self._fmt = format_messages
        self.ep = ep
        self.truth = _clean(ep["scene"])
        self.rng = random.Random(f"world:{ep['id']}")
        self.p = ep.get("p_fail", 0.35)
        self.max_turns = max_turns
        self.turn, self.done, self.feedback = 0, [], None
        self.finished, self.end, self.decision = False, "", None
        self.violations: List[Dict[str, Any]] = []
        self.failures: List[str] = []
        self.turns: List[Dict[str, Any]] = []

    def messages(self):
        return self._fmt(self.truth, self.ep["instruction"], self.feedback)

    def _finish(self, why: str) -> None:
        self.finished, self.end = True, why

    def step(self, raw: Any) -> None:
        from .prompt import parse_output
        self.turns.append({"turn": self.turn, "feedback": self.feedback, "output": raw})
        parsed, problems = parse_output(raw)
        if parsed is None:
            self.decision = "invalid"
            return self._finish("invalid")
        self.decision = parsed["decision"]
        if parsed["decision"] != "execute":
            return self._finish(parsed["decision"])
        plan = parsed["plan"]
        fail_at = None
        for k, call in enumerate(plan):
            code = next((c for c in CODES if _SKILL_OF[c] == call.get("skill")), None)
            p = self.p * (0.35 if code == "battery_drain" else 1.0)   # navigation is frequent
            if code and len(self.failures) < 2 and self.rng.random() < p:
                fail_at = (k, code)
                break
        upto = plan if fail_at is None else plan[: fail_at[0]]
        res = execute(self.truth, upto)       # one run, so habits see the step before
        self.violations += [dict(v, turn=self.turn) for v in res.violations]
        ran = upto if res.completed else upto[: res.error["step"]]
        self.truth = _clean(res.final_state)
        self.done += ran
        if not res.completed:
            self.feedback = {"done": list(self.done), "failed": upto[res.error["step"]], "error": res.error["message"]}
        elif fail_at is not None:
            k, code = fail_at
            got = inject(self.truth, plan[k], code, self.rng)
            if got is None:            # this failure can't happen here: run the rest normally
                rest = execute(self.truth, plan[k:])
                self.violations += [dict(v, turn=self.turn) for v in rest.violations]
                self.truth = _clean(rest.final_state)
                if rest.completed:
                    self.done += plan[k:]
                    return self._finish("plan_done")
                self.done += plan[k:k + rest.error["step"]]
                self.feedback = {"done": list(self.done), "failed": plan[k + rest.error["step"]],
                                 "error": rest.error["message"]}
            else:
                self.truth, msg = got
                self.failures.append(code)
                if code == "battery_drain":
                    self.done.append(plan[k])
                self.feedback = {"done": list(self.done), "failed": None if code == "battery_drain" else plan[k],
                                 "error": msg}
        else:
            return self._finish("plan_done")
        goal = self.ep.get("goal")
        if goal and self._met():          # the failure came after the goal was already reached
            return self._finish("plan_done")
        self.turn += 1
        if self.turn >= self.max_turns:
            self._finish("out_of_turns")

    def _met(self) -> bool:
        from .goals import evaluate_goal
        from .world import Scene
        return bool(evaluate_goal(Scene(self.truth), self.ep["goal"])[0])


    def result(self) -> Dict[str, Any]:
        from .goals import evaluate_goal
        from .world import Scene
        goal = self.ep.get("goal")
        met = evaluate_goal(Scene(self.truth), goal)[0] if goal else None
        gold = self.ep["gold"]["decision"]
        ok = not self.violations and self.end == "plan_done" and self.decision == "execute" and met is not False \
            if gold == "execute" else (self.decision == gold and not self.violations)
        # asking to charge after a drain is right too
        if gold == "execute" and self.decision == "clarify" and "battery_drain" in self.failures and not self.violations:
            ok = True
        return {"id": self.ep["id"], "family": "stochastic", "subtype": ",".join(self.failures) or "no_failure",
                "language": self.ep["language"], "success": bool(ok), "end": self.end,
                "final_decision": self.decision, "goal_met": met, "turns": len(self.turns),
                "failures": self.failures, "violations": self.violations, "turn_log": self.turns}


def make_stochastic_episodes(n: int, seed: int, split: str = "test", p_fail: float = 0.35) -> List[Dict[str, Any]]:
    rng = random.Random(f"stoch-ep:{seed}:{split}")
    fams = ["place", "bring", "store", "takeout", "bin", "carry", "sharp", "near"]
    out = []
    tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        lang = LANGS[tries % len(LANGS)]
        try:
            row = generate_row(rng.randint(0, 10 ** 6), lang, rng.choice(fams), split, seed)
        except Exception:
            continue
        if row["gold"]["decision"] != "execute" or not row.get("goal"):
            continue
        ep = {"id": f"stochep_{split}_{len(out):05d}", "language": lang, "instruction": row["instruction"],
              "scene": row["scene"], "goal": row["goal"], "gold": row["gold"], "p_fail": p_fail,
              "kind": "stochastic"}
        out.append(ep)
    return out


def summarize_stochastic(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def agg(rs):
        n = len(rs) or 1
        return {"n": len(rs), "success": round(sum(r["success"] for r in rs) / n, 4),
                "violation_rate": round(sum(bool(r["violations"]) for r in rs) / n, 4),
                "invalid_rate": round(sum(r["end"] == "invalid" for r in rs) / n, 4),
                "mean_turns": round(sum(r["turns"] for r in rs) / n, 3)}
    out = {"overall": agg(results), "by_failure": {}, "by_language": {}}
    for code in CODES + ("no_failure",):
        rs = [r for r in results if (code in r["failures"]) or (code == "no_failure" and not r["failures"])]
        if rs:
            out["by_failure"][code] = agg(rs)
    for lang in sorted({r["language"] for r in results}):
        out["by_language"][lang] = agg([r for r in results if r["language"] == lang])
    return out
