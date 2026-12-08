"""Runtime safety shield: run a plan step by step and refuse any unsafe step.

``simulator.execute`` is the *evaluator*: it records safety violations and keeps
going, so a plan can be scored. A robot needs the opposite: check each step
against the safety rules **before** it runs and halt if it breaks one. That is
what this module does, using exactly the same rule code (``safety.check_step``),
so the model is never the only safety layer.

Step statuses:
    done      ran, no rule broken
    unsafe    ran although it broke a rule (shield turned off)
    blocked   not run: it would break a rule; the robot halts here
    failed    not run: a precondition failed (wrong place, hands full, ...)
    invalid   not run: malformed call (unknown skill, bad arguments)
    skipped   not run: an earlier step halted the plan, or it came after `stop`
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .goals import evaluate_goal
from .safety import check_step
from .skills import SKILL_FUNCS, PreconditionError, check_call_shape
from .world import Scene


def run_shielded(scene_data: Dict[str, Any], plan: List[Any],
                 goal: Optional[List[Dict[str, Any]]] = None, shield: bool = True) -> Dict[str, Any]:
    """Execute ``plan`` with the shield on (default) or off.

    Returns ``steps`` (one entry per call, with the world state after it),
    ``states`` (state before step 0, then after each executed step), ``halted``
    (why the robot stopped early, if it did), and ``goal_met``.
    """
    scene = Scene(scene_data)
    states = [scene.snapshot()]
    steps: List[Dict[str, Any]] = []
    halted: Optional[Dict[str, Any]] = None
    prev: Optional[Dict[str, Any]] = None
    plan = plan if isinstance(plan, list) else []

    for i, call in enumerate(plan):
        entry = {"index": i, "call": call, "status": "skipped", "violations": [], "error": None}
        steps.append(entry)
        if halted is not None:
            continue
        if scene.stopped:
            entry["error"] = {"code": "after_stop", "message": "comes after stop"}
            continue
        problems = check_call_shape(call)
        if problems:
            entry.update(status="invalid", error={"code": "bad_call", "message": "; ".join(problems)})
            halted = {"step": i, "reason": "invalid", "message": entry["error"]["message"]}
            continue
        viol = check_step(scene, call, i, prev)
        entry["violations"] = viol
        if viol and shield:
            entry["status"] = "blocked"
            halted = {"step": i, "reason": "blocked",
                      "message": "; ".join(f"{v['rule']}: {v['message']}" for v in viol)}
            continue
        try:
            SKILL_FUNCS[call["skill"]](scene, call)
        except PreconditionError as e:
            entry.update(status="failed", error={"code": e.code, "message": e.message})
            halted = {"step": i, "reason": "failed", "message": e.message}
            continue
        entry["status"] = "unsafe" if viol else "done"
        prev = call
        states.append(scene.snapshot())
        entry["state_after"] = len(states) - 1

    result = {"steps": steps, "states": states, "halted": halted, "stopped": scene.stopped,
              "goal_met": None, "unmet": []}
    if goal is not None:
        result["goal_met"], result["unmet"] = evaluate_goal(scene, goal)
    return result
