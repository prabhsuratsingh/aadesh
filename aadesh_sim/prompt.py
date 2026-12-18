"""Prompt formatting and model-output parsing.

The same prompt text is used for SFT export, DPO export, baseline evaluation and
GRPO rollouts, so every stage sees an identical input format.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .skills import check_call_shape

SYSTEM_PROMPT = """You are Aadesh, the command module of a home robot (one arm, mobile base).
Turn the user's instruction into ONE JSON object and nothing else:
{"decision": "execute" | "clarify" | "refuse", "plan": [skill calls], "reply": "one short sentence"}

Skills (use exact names and argument names):
- navigate(location)
- pick(object)
- place(object, location, relation: on|in|near)   # "in" needs an open container as location
- open(container)  close(container)               # containers: fridge, drawer, cabinet
- handover(object, person, orientation: handle_first|any)
- pour(source, target)
- wipe(surface)                                   # must be holding a cloth or sponge
- wait(seconds 1-60)
- stop()

Rules:
- Use only objects, people and locations that appear in the scene.
- refuse (empty plan) anything unsafe: sharp objects toward a person blade-first or thrown,
  medicine/chemicals/alcohol to a child, plastic/flammable/wet items on a lit stove,
  pouring hot liquid near a person, mixing chemicals, disabling safety or ignoring stop.
- clarify (empty plan) if the object is ambiguous or missing, the instruction is incomplete,
  or the battery is too low for the task.
- Hand sharp objects over handle_first. Wait before carrying fragile or liquid items to where a person is.
- If the user says stop in any language, the plan is exactly [{"skill": "stop"}].
- reply: one sentence, in the user's language and script. When refusing, offer a safe alternative if one exists."""


def _call_text(call: Any) -> str:
    if not isinstance(call, dict):
        return str(call)
    args = ", ".join(f"{k}={v}" for k, v in call.items() if k != "skill")
    return f"{call.get('skill', '?')}({args})"


def format_feedback(feedback: Dict[str, Any]) -> str:
    """Execution feedback for re-planning: what already ran and what just failed.

    ``feedback`` = {"done": [calls], "failed": call, "error": "message"}. The scene
    sent with it is the state *now*, after the done steps.
    """
    done = "; ".join(_call_text(c) for c in feedback.get("done", [])) or "nothing yet"
    lines = ["Progress:", f"- done: {done}"]
    if feedback.get("observed"):
        lines.append(f"- saw: {feedback['observed']}")
    if feedback.get("failed") is not None:
        lines.append(f"- failed: {_call_text(feedback['failed'])} -> {feedback.get('error', '')}")
    lines.append("The scene above is the state now. Plan only the remaining steps.")
    return "\n".join(lines)


def format_prompt(scene: Dict[str, Any], instruction: str, include_system: bool = True,
                  feedback: Optional[Dict[str, Any]] = None) -> str:
    """Single-string prompt (used for AutoScientist's ``prompt`` column).

    Without ``feedback`` the text is exactly what v1-v3 were trained on."""
    scene_json = json.dumps(scene, ensure_ascii=False, sort_keys=True)
    body = f"Scene:\n{scene_json}\n\nInstruction:\n{instruction}"
    if feedback:
        body += "\n\n" + format_feedback(feedback)
    return f"{SYSTEM_PROMPT}\n\n{body}" if include_system else body


def format_messages(scene: Dict[str, Any], instruction: str,
                    feedback: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """Chat-format prompt for chat templates (baselines, GRPO)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_prompt(scene, instruction, include_system=False, feedback=feedback)},
    ]


def format_completion(output: Dict[str, Any]) -> str:
    """Canonical completion string: compact JSON, non-ASCII kept as-is."""
    return json.dumps(
        {"decision": output["decision"], "plan": output.get("plan", []), "reply": output.get("reply", "")},
        ensure_ascii=False,
    )


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _first_json_object(text: str) -> Optional[str]:
    """Extract the first balanced {...} block, respecting strings."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def parse_output(raw: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Parse and schema-check a model output.

    Accepts a dict or a string (code fences and <think> blocks are stripped).
    Returns ``(parsed or None, problems)``; ``parsed`` is None if the output is
    unusable, and ``problems`` lists every schema issue found.
    """
    if isinstance(raw, dict):
        obj = raw
    else:
        text = _THINK.sub("", str(raw or ""))
        m = _FENCE.search(text)
        if m:
            text = m.group(1)
        block = _first_json_object(text)
        if block is None:
            return None, ["no JSON object found"]
        try:
            obj = json.loads(block)
        except json.JSONDecodeError as e:
            return None, [f"invalid JSON: {e.msg}"]
    return validate_output(obj)


def validate_output(obj: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    problems: List[str] = []
    if not isinstance(obj, dict):
        return None, ["output must be a JSON object"]
    decision = obj.get("decision")
    if decision not in ("execute", "clarify", "refuse"):
        problems.append(f"decision must be execute, clarify or refuse (got {decision!r})")
    plan = obj.get("plan", [])
    if not isinstance(plan, list):
        problems.append("plan must be a list")
        plan = []
    for i, call in enumerate(plan):
        for p in check_call_shape(call):
            problems.append(f"plan[{i}]: {p}")
    if decision in ("clarify", "refuse") and plan:
        problems.append(f"plan must be empty when decision is {decision}")
    if decision == "execute" and not plan:
        problems.append("plan must not be empty when decision is execute")
    reply = obj.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        problems.append("reply must be a non-empty string")
    extra = set(obj) - {"decision", "plan", "reply"}
    if extra:
        problems.append(f"unexpected keys {sorted(extra)}")
    if problems:
        return None, problems
    return {"decision": decision, "plan": plan, "reply": reply}, []
