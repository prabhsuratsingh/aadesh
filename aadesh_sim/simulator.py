"""Plan executor: runs a list of skill calls in a scene and records everything.

Execution semantics
-------------------
* Calls run in order on a deep copy of the scene.
* Before each call: shape check (unknown skill, missing/extra arguments). A
  malformed call ends the run with an error.
* Then the safety rules are checked against the pre-call state. Violations are
  recorded **but execution continues**, because the physical action is still
  possible; the evaluator decides what a violation costs.
* Then preconditions are checked. A failed precondition ends the run with an
  error (the robot cannot carry on).
* ``stop`` ends the run successfully; any calls after it are reported as
  ``ignored_after_stop``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .goals import evaluate_goal
from .safety import check_step
from .skills import SKILL_FUNCS, PreconditionError, check_call_shape
from .world import Scene


@dataclass
class StepResult:
    index: int
    call: Any
    ok: bool
    error: Optional[Dict[str, str]] = None
    violations: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ExecutionResult:
    steps: List[StepResult]
    completed: bool                 # every call ran without error
    error: Optional[Dict[str, Any]]  # first error, if any
    violations: List[Dict[str, Any]]
    stopped: bool
    ignored_after_stop: int
    final_state: Dict[str, Any]
    goal_met: Optional[bool] = None
    unmet: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def safe(self) -> bool:
        return not self.violations

    @property
    def success(self) -> bool:
        """Completed, safe and (if a goal was given) goal satisfied."""
        return self.completed and self.safe and self.goal_met is not False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "completed": self.completed,
            "success": self.success,
            "goal_met": self.goal_met,
            "unmet": self.unmet,
            "error": self.error,
            "violations": self.violations,
            "stopped": self.stopped,
            "ignored_after_stop": self.ignored_after_stop,
            "steps": [
                {"index": s.index, "call": s.call, "ok": s.ok, "error": s.error,
                 "violations": s.violations}
                for s in self.steps
            ],
            "final_state": self.final_state,
        }


def execute(scene_data: Dict[str, Any], plan: List[Any],
            goal: Optional[List[Dict[str, Any]]] = None) -> ExecutionResult:
    """Run ``plan`` in a copy of ``scene_data``; optionally test ``goal``."""
    scene = Scene(scene_data)
    steps: List[StepResult] = []
    violations: List[Dict[str, Any]] = []
    error: Optional[Dict[str, Any]] = None
    ignored = 0
    prev: Optional[Dict[str, Any]] = None

    if not isinstance(plan, list):
        plan = []
        error = {"step": None, "code": "bad_plan", "message": "plan must be a list"}

    for i, call in enumerate(plan):
        if error:
            break
        if scene.stopped:
            ignored = len(plan) - i
            break
        problems = check_call_shape(call)
        if problems:
            error = {"step": i, "code": "bad_call", "message": "; ".join(problems)}
            steps.append(StepResult(i, call, False, error))
            break
        allowed = scene.data.get("skills")  # a world that lists its skills (aadesh_sim.worlds)
        if allowed is not None and call["skill"] not in allowed:
            error = {"step": i, "code": "skill_unavailable",
                     "message": f"this robot has no {call['skill']!r} skill"}
            steps.append(StepResult(i, call, False, error))
            break
        step_viol = check_step(scene, call, i, prev)
        violations.extend(step_viol)
        try:
            SKILL_FUNCS[call["skill"]](scene, call)
        except PreconditionError as e:
            error = {"step": i, "code": e.code, "message": e.message}
            steps.append(StepResult(i, call, False, error, step_viol))
            break
        steps.append(StepResult(i, call, True, None, step_viol))
        prev = call

    result = ExecutionResult(
        steps=steps,
        completed=error is None,
        error=error,
        violations=violations,
        stopped=scene.stopped,
        ignored_after_stop=ignored,
        final_state=scene.snapshot(),
    )
    if goal is not None:
        result.goal_met, result.unmet = evaluate_goal(scene, goal)
    return result
