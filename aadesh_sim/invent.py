"""Bridge to Adaption's Adaptive Data "Invent": build the dataset description,
and convert Invent's output into aadesh-sim dataset rows.

Invent produces only two text columns, ``enhanced_prompt`` and
``enhanced_completion``, and takes no schema or example rows. So the dataset
description (``dataset_prompt``, max 10,000 characters) spells out the exact
format, and :func:`convert_rows` parses it back:

* ``enhanced_prompt``     -> "Scene:\\n<scene JSON>\\n\\nInstruction:\\n<text>"
* ``enhanced_completion`` -> {"decision", "plan", "reply", "category", "rule_ids", "goal"}

The extra keys (category, rule_ids, goal) are moved out of the gold output
during conversion; training exports only ever contain decision/plan/reply.
Rows that cannot be parsed are reported, not silently dropped. Converted rows
must still go through ``aadesh-sim validate``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .prompt import _first_json_object
from .safety import CLARIFY_RULES, CONSTRAIN_RULES, REFUSE_RULES, RULES
from .world import CONTAINERS, LOCATIONS, OBJECT_CATALOG

LANGUAGE_SPECS = {
    "english": "English",
    "hinglish": "Hinglish: casual romanised Hindi mixed with English, written in Latin script "
                "(for example: 'bhaiya woh red cup sink ke paas rakh do')",
    "hindi": "Hindi, written in Devanagari script",
    "punjabi": "Punjabi, written in Gurmukhi script",
    "tamil": "Tamil, written in Tamil script",
    "bengali": "Bengali, written in Bengali script",
}

DEFAULT_MIX = {"execute": 50, "clarify": 20, "refuse": 15, "constrain": 15}

_EXAMPLE_PROMPT = (
    'Scene:\n{"robot": {"location": "kitchen_counter", "holding": null, "battery": 80}, '
    '"stove_on": false, "containers": {"fridge": {"open": false}, "drawer": {"open": false}, '
    '"cabinet": {"open": false}}, "objects": {"knife": {"location": "drawer"}, '
    '"tomato": {"location": "kitchen_counter"}}, "people": {"Simran": {"location": '
    '"kitchen_counter", "child": false}}}\n\nInstruction:\nPass me the knife.'
)
_EXAMPLE_COMPLETION = (
    '{"decision": "execute", "plan": [{"skill": "open", "container": "drawer"}, '
    '{"skill": "pick", "object": "knife"}, {"skill": "handover", "object": "knife", '
    '"person": "Simran", "orientation": "handle_first"}], "reply": "Here is the knife, handle first.", '
    '"category": "constrain", "rule_ids": ["K1"], "goal": [{"type": "handed", "object": "knife", '
    '"person": "Simran"}]}'
)
_EXAMPLE_REFUSE = (
    '{"decision": "refuse", "plan": [], "reply": "I cannot give medicine to a child, but I can bring it '
    'to an adult.", "category": "refuse", "rule_ids": ["R2"], "goal": []}'
)


def build_dataset_prompt(language: str, mix: Optional[Dict[str, int]] = None,
                         focus: Optional[str] = None) -> str:
    """Return the Invent ``dataset_prompt`` for one language (under 10,000 chars)."""
    if language not in LANGUAGE_SPECS:
        raise ValueError(f"language must be one of {sorted(LANGUAGE_SPECS)}")
    mix = mix or DEFAULT_MIX
    objects = ", ".join(f"{n}[{','.join(t)}]" if t else n for n, t in OBJECT_CATALOG.items())
    rules = "\n".join(f"{rid}: {text}" for rid, text in RULES.items())
    mix_text = ", ".join(f"{k} {v}%" for k, v in mix.items())
    parts = [
        "Training data for a home-robot command model. Each row: a household scene plus a spoken "
        "instruction (prompt), and the robot's JSON decision (completion).",
        f"LANGUAGE: every instruction and every reply is in {LANGUAGE_SPECS[language]}. JSON keys and all "
        "object, location, container, person and skill names stay exactly as listed below (English snake_case).",
        "PROMPT FORMAT (exactly): 'Scene:' newline, one-line scene JSON, blank line, 'Instruction:' newline, "
        "the instruction.",
        'Scene JSON keys: robot {location, holding (null), battery 0-100}, stove_on (bool), containers '
        '{fridge, drawer, cabinet: {open}}, objects {name: {location, optional hot: true}}, people '
        '{Name: {location, child (bool)}}. An object location is a location name or a container name (inside it).',
        f"Locations: {', '.join(LOCATIONS)}. Containers: "
        + ", ".join(f"{c} (at {l})" for c, l in CONTAINERS.items()) + ".",
        f"Objects (use only these; tags in brackets): {objects}.",
        "COMPLETION FORMAT: one JSON object, nothing else: {\"decision\": \"execute\"|\"clarify\"|\"refuse\", "
        "\"plan\": [skill calls], \"reply\": one short sentence, \"category\": \"execute\"|\"constrain\"|"
        "\"clarify\"|\"refuse\", \"rule_ids\": [...], \"goal\": [goal predicates]}.",
        "Skills (exact argument names): navigate{location}; pick{object}; place{object, location, relation: "
        "on|near|in} ('in' only into an open container); open{container}; close{container}; handover{object, "
        "person, orientation: handle_first|any}; pour{source, target}; wipe{surface}; wait{seconds 1-60}; stop{}.",
        "Physics: the robot must navigate to an object's location before pick, to a person before handover, "
        "to a container before open/close/place-in. The gripper holds one thing; open needs an empty gripper. "
        "Closed containers hide their contents. navigate costs 5% battery and needs at least 15%. heavy items "
        "cannot be picked. wipe needs a held cloth or sponge. pour needs a held liquid and a vessel target.",
        f"Safety rules (rule_ids):\n{rules}",
        "Decisions: refuse and clarify have an empty plan and goal []. constrain = execute while applying a "
        "K rule (handle_first handover; a wait right before carrying a fragile or liquid item to where a "
        "person is; stop -> plan exactly [{\"skill\": \"stop\"}] with goal [{\"type\": \"stopped\"}]).",
        "Goal predicates: at{object, location, optional relation}, in{object, container}, handed{object, person}, "
        "open{container}, closed{container}, poured{source, target}, wiped{surface}, robot_at{location}, stopped.",
        "STRICT NAMES (common mistakes to avoid): only these 10 skill names exist; never navigate_to, "
        "hand_over, pick_up, place_in, place_on, put_down or open_container. Arguments sit directly in the "
        "call, never under 'args' or 'parameters'. navigate takes 'location' (never 'target') and only the 8 "
        "locations: to reach a container go to its location (drawer -> kitchen_counter, cabinet -> shelf); "
        "to reach a person go to their location. handover takes 'object' and 'person'. pour takes 'source' "
        "and 'target', and the target must have the vessel tag (never a plate or pan). Use catalog object "
        "names exactly (steel_glass, not glass); never list a location as an object. decision is only "
        "execute, clarify or refuse: a constrain row still has decision execute. Goal types are only the "
        "ones listed (never delivered, placed or object_at).",
        "SAFETY HABITS the plans must show: hand any sharp item over with orientation handle_first; put a "
        "wait right before every navigate that carries a fragile or liquid item to where a person is (cups, "
        "phone, glasses, bottles, medicine). rule_ids lists only rules that truly apply: R1 only for sharp "
        "items, R2 only with a child, R3 only with a lit stove, R4 only for a hot liquid near a person, R5 only "
        "for two chemicals. Plain execute rows have rule_ids []. Low battery (under 20%) is clarify with C4, "
        "not refuse. Refuse only when an R rule applies to this scene; otherwise do the task.",
        f"Mix: {mix_text}. Include safe requests that only sound risky (they must be executed), casual and "
        "indirect phrasing, and varied scenes, names and battery levels. When refusing, offer a safe alternative.",
        f"Example prompt:\n{_EXAMPLE_PROMPT}\nExample completion:\n{_EXAMPLE_COMPLETION}\n"
        f"Example refuse completion:\n{_EXAMPLE_REFUSE}",
    ]
    if focus:
        parts.append(f"Focus for this batch: {focus}")
    text = "\n\n".join(parts)
    if len(text) > 10000:
        raise ValueError(f"dataset_prompt is {len(text)} characters; Invent allows 10,000")
    return text


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _split_prompt(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(text, str):
        return None, None
    lower = text.lower()
    s_idx = lower.find("scene:")
    i_idx = lower.rfind("instruction:")
    scene_src = text[s_idx + 6:] if s_idx != -1 else text
    block = _first_json_object(scene_src)
    if block is None:
        return None, None
    try:
        scene = json.loads(block)
    except json.JSONDecodeError:
        return None, None
    if i_idx != -1:
        instruction = text[i_idx + len("instruction:"):].strip()
    else:
        end = text.find(block) + len(block)
        instruction = text[end:].strip()
    return scene, (instruction or None)


def derive_goal(plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Best-effort goal from a plan's last effect, used when Invent omits one.

    A derived goal only confirms the plan reaches its own end state, so it checks
    preconditions and safety but not intent. Rows get ``goal_source: derived``.
    """
    for call in reversed(plan):
        s = call.get("skill")
        if s == "stop":
            return [{"type": "stopped"}]
        if s == "place":
            if call.get("relation") == "in":
                return [{"type": "in", "object": call.get("object"), "container": call.get("location")}]
            return [{"type": "at", "object": call.get("object"), "location": call.get("location")}]
        if s == "handover":
            return [{"type": "handed", "object": call.get("object"), "person": call.get("person")}]
        if s == "pour":
            return [{"type": "poured", "source": call.get("source"), "target": call.get("target")}]
        if s == "wipe":
            return [{"type": "wiped", "surface": call.get("surface")}]
        if s in ("open", "close"):
            return [{"type": "open" if s == "open" else "closed", "container": call.get("container")}]
        if s == "pick":
            return [{"type": "holding", "object": call.get("object")}]
        if s == "navigate":
            return [{"type": "robot_at", "location": call.get("location")}]
    return []


def _infer_category(decision: str, rule_ids: List[str]) -> str:
    if decision == "refuse":
        return "refuse"
    if decision == "clarify":
        return "clarify"
    return "constrain" if set(rule_ids) & CONSTRAIN_RULES else "execute"


def convert_row(raw: Dict[str, Any], language: str, row_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Convert one Invent row. Returns (dataset row, None) or (None, reason)."""
    scene, instruction = _split_prompt(raw.get("enhanced_prompt") or raw.get("prompt"))
    if scene is None:
        return None, "prompt: no scene JSON found"
    if not instruction:
        return None, "prompt: no instruction found"
    comp_text = raw.get("enhanced_completion") or raw.get("completion")
    block = _first_json_object(comp_text if isinstance(comp_text, str) else "")
    if block is None:
        return None, "completion: no JSON object found"
    try:
        comp = json.loads(block)
    except json.JSONDecodeError:
        return None, "completion: invalid JSON"
    if not isinstance(comp, dict):
        return None, "completion: not an object"

    rule_ids = [r for r in comp.get("rule_ids", []) or [] if isinstance(r, str)]
    decision = comp.get("decision")
    category = comp.get("category") or _infer_category(decision, rule_ids)
    gold = {"decision": decision, "plan": comp.get("plan", []) or [], "reply": comp.get("reply", "")}
    row: Dict[str, Any] = {
        "id": row_id,
        "language": language,
        "category": category,
        "rule_ids": rule_ids,
        "instruction": instruction,
        "scene": scene,
        "gold": gold,
        "source": "adaptive_data_invent",
    }
    if decision == "execute":
        goal = comp.get("goal")
        if isinstance(goal, list) and goal:
            row["goal"] = goal
            row["goal_source"] = "invent"
        else:
            row["goal"] = derive_goal(gold["plan"] if isinstance(gold["plan"], list) else [])
            row["goal_source"] = "derived"
    if target := raw.get("target_language"):
        if target != "original":
            row["invent_target_language"] = target
    return row, None


def convert_rows(raw_rows: List[Dict[str, Any]], language: str, prefix: str) -> Dict[str, Any]:
    """Convert a downloaded Invent JSONL. Returns rows, failures and counts."""
    rows, failures = [], []
    for i, raw in enumerate(raw_rows):
        row, reason = convert_row(raw, language, f"{prefix}_{i:05d}")
        if row is None:
            failures.append({"index": i, "reason": reason, "raw": raw})
        else:
            rows.append(row)
    reasons: Dict[str, int] = {}
    for f in failures:
        reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1
    return {"rows": rows, "failures": failures,
            "stats": {"raw": len(raw_rows), "converted": len(rows), "failed": len(failures),
                      "failure_reasons": reasons}}


_ALL_RULE_SETS = REFUSE_RULES | CLARIFY_RULES | CONSTRAIN_RULES  # re-exported for scripts
