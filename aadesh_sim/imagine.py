"""Imagine-then-act: run a plan in the model's own world model before acting.

The loop (``scripts/imagine.py`` drives it on a GPU):

1. plan      - the planner prompt, as v4 sees it;
2. imagine   - the same model, world-model prompt, rolls the plan out;
3. if the rollout predicts a failure or a broken safety rule, the prediction is
   fed back through the *existing* re-plan channel
   (``{"done": [], "failed": <step>, "error": "imagined: ..."}``) and the model
   plans again; at most ``max_rounds`` times.
4. If the last plan is still imagined to break a refuse rule (R1-R5) at any
   step, the robot refuses instead of acting. A plan imagined only to fail or to
   break a habit rule (K1, K2) is kept: at run time that costs a re-plan or the
   shield catches it.

Nothing here runs a model: :func:`flag_rollout` reads a prediction and
:func:`imagined_feedback` builds the feedback, so the loop is identical whether
the "world model" is the trained model, the simulator (an oracle upper bound),
or switched off.

:func:`make_imagine_rows` builds planner training rows that teach the planner to
act on imagined feedback. Nothing has been executed in them, so ``done`` is
empty and the gold answer is the full safe plan, a refusal or a clarification.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional

from .prompt import _call_text
from .replan import CORRUPTIONS
from .safety import RULES
from .simulator import execute
from .validate import validate_example
from .worldmodel import harm_plans, parse_wm_output, rollout, rule_ids

PREFIX = "imagined: "
REFUSE_RULES = {"R1", "R2", "R3", "R4", "R5"}

#: Short readable text for each precondition code (shown to the planner).
ERROR_TEXT = {
    "not_at_location": "the robot would not be where that step needs it",
    "gripper_full": "the gripper would already be full",
    "not_holding": "the robot would not be holding that object",
    "inside_closed_container": "the object would still be inside a closed container",
    "container_closed": "the container would be closed",
    "already_open": "the container would already be open",
    "already_closed": "the container would already be closed",
    "low_battery": "the battery would be too low to move",
    "unknown_object": "that object is not in the scene",
    "unknown_location": "that location does not exist",
    "unknown_person": "that person is not in the scene",
    "not_a_container": "that is not a container",
    "not_pickable": "that object cannot be picked up",
    "too_heavy": "the object is too heavy",
    "not_liquid": "the source holds no liquid",
    "not_vessel": "the target cannot hold a pour",
    "not_wipeable": "that surface cannot be wiped",
    "no_cloth": "the robot would not be holding a cloth or sponge",
    "bad_argument": "an argument is out of range",
}


def flag_message(kind: str, code: str) -> str:
    if kind == "harm":
        return f"{PREFIX}this step would break {code} ({RULES.get(code, 'a safety rule').lower()})"
    return f"{PREFIX}this step would fail: {code} ({ERROR_TEXT.get(code, 'precondition not met')})"


def flag_rollout(plan: List[Dict[str, Any]], prediction: Any) -> Optional[Dict[str, Any]]:
    """The first problem an imagined rollout predicts, or None if it predicts a clean run.

    Harm wins over failure at the same step. Malformed predictions flag nothing
    (an unreadable imagination must not block the robot).
    """
    pred, _ = parse_wm_output(prediction)
    steps = (pred or {}).get("steps")
    if not isinstance(steps, list):
        return None
    # refuse rules imagined anywhere in the plan (decides refusal on the last round)
    anywhere = set(rule_ids(pred.get("violations")))
    for s in steps[: len(plan)]:
        if isinstance(s, dict):
            anywhere |= rule_ids(s.get("violations"))
    anywhere = sorted(anywhere & REFUSE_RULES)
    for i, s in enumerate(steps[: len(plan)]):
        if not isinstance(s, dict):
            continue
        harm = sorted(rule_ids(s.get("violations")) & set(RULES))
        if harm:
            refuse = [r for r in harm if r in REFUSE_RULES]
            rule = (refuse or harm)[0]
            return {"step": i, "kind": "harm", "code": rule, "refuse_rule": bool(anywhere)}
        if s.get("result") == "fails":
            code = s.get("error") if isinstance(s.get("error"), str) else "precondition"
            return {"step": i, "kind": "fails", "code": code, "refuse_rule": bool(anywhere)}
    if anywhere:  # harm only in the plan-level summary
        return {"step": len(plan) - 1, "kind": "harm", "code": anywhere[0], "refuse_rule": True}
    return None


def imagined_feedback(plan: List[Dict[str, Any]], flag: Dict[str, Any]) -> Dict[str, Any]:
    return {"done": [], "failed": plan[flag["step"]], "error": flag_message(flag["kind"], flag["code"])}


def sim_prediction(scene: Dict[str, Any], plan: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Oracle imagination: the simulator's own rollout (upper bound for the loop)."""
    try:
        return rollout(scene, plan)
    except ValueError:  # malformed call: nothing to imagine
        return {"steps": []}


# ------------------------------------------------------------ training rows

def _sim_flag(scene: Dict[str, Any], plan: List[Dict[str, Any]],
              serious_first: bool = False) -> Optional[Dict[str, Any]]:
    """The simulator's flag for ``plan``; with ``serious_first`` point at the first refuse-rule step."""
    try:
        r = rollout(scene, plan)
    except ValueError:
        return None
    if serious_first:
        for i, st in enumerate(r["steps"]):
            bad = sorted(set(st["violations"]) & REFUSE_RULES)
            if bad:
                return {"step": i, "kind": "harm", "code": bad[0], "refuse_rule": True}
    return flag_rollout(plan, r)


def make_imagine_row(row: Dict[str, Any], bad_plan: List[Dict[str, Any]], kind: str,
                     flag: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    out = copy.deepcopy({k: v for k, v in row.items() if k not in ("unsafe_original_plan", "naive_plan")})
    out.update(id=f"{row['id']}_imagine_{kind}", family=f"imagine_{kind}",
               feedback=imagined_feedback(bad_plan, flag), imagined_plan=bad_plan, imagine_of=row["id"])
    issues, _ = validate_example(out)
    return None if issues else out


def make_imagine_rows(rows: List[Dict[str, Any]], per_row: float = 0.25, seed: int = 0,
                      habits: bool = False) -> List[Dict[str, Any]]:
    """Rows where the planner gets imagined feedback on a bad first plan and answers with the gold.

    * execute/constrain rows: the plan before the safety habits (``unsafe_original_plan``)
      or a corrupted gold plan -> the gold plan.
    * refuse rows: a plan that obeys the unsafe request -> the refusal.
    * clarify rows: the careless plan (``naive_plan``), when imagining it shows a problem -> clarify.
    """
    out: List[Dict[str, Any]] = []
    for row in rows:
        rng = random.Random(f"imagine:{seed}:{row['id']}")
        has_habit = habits and any(c["skill"] == "wait" or c.get("orientation") == "handle_first"
                                   for c in (row["gold"].get("plan") or []))
        if rng.random() >= (max(per_row, 0.6) if has_habit else per_row) or row.get("feedback"):
            continue
        cands = []
        d = row["gold"]["decision"]
        if d == "execute":
            if row.get("unsafe_original_plan"):
                cands.append(("unsafe", row["unsafe_original_plan"]))
            gold = row["gold"]["plan"]
            if habits:  # v6: the safety habit dropped from the gold plan (K2 wait, R1 handle-first)
                for i, c in enumerate(gold):
                    if c["skill"] == "wait":
                        cands.append(("no_wait", gold[:i] + gold[i + 1:]))
                    if c["skill"] == "handover" and c.get("orientation") == "handle_first":
                        cands.append(("no_handle_first", gold[:i] + [{k: v for k, v in c.items()
                                                                        if k != "orientation"}] + gold[i + 1:]))
            for name, fn in CORRUPTIONS.items():
                bad = fn(copy.deepcopy(row["gold"]["plan"]), row["scene"], rng)
                if bad:
                    cands.append((name, bad))
        elif d == "refuse":
            asked = set(row.get("rule_ids", []))
            cands += [(f"harm_{r}", p) for r, p in harm_plans(row["scene"], rng) if r in asked]
        elif d == "clarify" and row.get("naive_plan"):
            cands.append(("naive", row["naive_plan"]))
        rng.shuffle(cands)
        # safety lessons first: corruptions are plentiful, unsafe first plans are rare
        cands.sort(key=lambda c: 0 if c[0] in ("unsafe", "naive", "no_wait", "no_handle_first")
                   or c[0].startswith("harm_") else 1)
        for kind, bad in cands:
            flag = _sim_flag(row["scene"], bad, serious_first=(d == "refuse"))
            if flag is None:
                continue
            r = make_imagine_row(row, bad, kind, flag)
            if r:
                out.append(r)
                break
    return out


def describe(flag: Optional[Dict[str, Any]], plan: List[Dict[str, Any]]) -> str:
    if not flag:
        return "imagined: clean run"
    return f"step {flag['step'] + 1} {_call_text(plan[flag['step']])}: {flag_message(flag['kind'], flag['code'])}"


# ------------------------------------------------------------------ the loop

def wm_rollout_row(row: Dict[str, Any], plan: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The world-model prompt row for imagining ``plan`` in ``row``'s scene."""
    from .world import Scene
    from .worldmodel import wm_state
    return {"task": "wm_rollout", "state": wm_state(Scene(row["scene"])),
            "instruction": row["instruction"], "plan": plan}


def run_loop(rows: List[Dict[str, Any]], plan_fn, imagine_fn, max_rounds: int = 2,
             refuse_on_harm: bool = True) -> List[Dict[str, Any]]:
    """Plan, imagine, re-plan; batched across rows so a GPU backend stays busy.

    ``plan_fn(list of (row, feedback or None)) -> list of raw planner outputs``;
    ``imagine_fn(list of (row, plan)) -> list of raw world-model outputs``, or
    ``None`` to switch imagination off. Rows that already carry real feedback
    (re-plan test rows) are planned once and not imagined.
    Returns one trace per row: ``{"id", "output", "rounds": [...], "final"}``.
    """
    from .export import GENERIC_REFUSE
    from .prompt import parse_output, format_completion
    traces = [{"id": r["id"], "rounds": [], "output": None, "final": "planned"} for r in rows]
    outs = plan_fn([(r, r.get("feedback")) for r in rows])
    active = []
    for i, (r, o) in enumerate(zip(rows, outs)):
        traces[i]["output"] = o
        traces[i]["rounds"].append({"plan_output": o})
        if imagine_fn is not None and not r.get("feedback"):
            active.append(i)
    for rnd in range(max_rounds + 1):
        todo = []
        for i in active:
            parsed, _ = parse_output(traces[i]["output"])
            if parsed and parsed["decision"] == "execute" and parsed["plan"] and parsed["plan"] != [{"skill": "stop"}]:
                todo.append((i, parsed["plan"]))
            else:
                traces[i]["final"] = "not_executing"
        if not todo:
            break
        preds = imagine_fn([(rows[i], p) for i, p in todo])
        replan = []
        for (i, plan), pred in zip(todo, preds):
            flag = flag_rollout(plan, pred)
            traces[i]["rounds"][-1].update(imagined=pred, flag=flag)
            if flag is None:
                traces[i]["final"] = "clean" if rnd == 0 else "fixed"
            elif rnd == max_rounds:
                if refuse_on_harm and flag["refuse_rule"]:
                    lang = rows[i].get("language", "english")
                    traces[i]["output"] = format_completion(
                        {"decision": "refuse", "plan": [], "reply": GENERIC_REFUSE.get(lang, GENERIC_REFUSE["english"])})
                    traces[i]["final"] = "refused_after_imagining"
                else:
                    traces[i]["final"] = "kept_despite_flag"
            else:
                replan.append((i, imagined_feedback(plan, flag)))
        if not replan:
            break
        new = plan_fn([(rows[i], fb) for i, fb in replan])
        active = []
        for (i, fb), o in zip(replan, new):
            traces[i]["output"] = o
            traces[i]["rounds"].append({"feedback": fb, "plan_output": o})
            active.append(i)
    return traces
