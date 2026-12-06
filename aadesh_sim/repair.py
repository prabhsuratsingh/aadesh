"""Deterministic repair and relabelling of generated rows (e.g. from Invent).

Generators often get the *intent* right and the *format* wrong: ``navigate``
with ``"target"`` instead of ``"location"``, skills named ``hand_over`` or
``navigate_to``, arguments nested under ``"args"``, goals called
``delivered``. They also attach rule labels loosely (``R1`` on everything).

This module fixes what can be fixed mechanically and records every change in
``row["repairs"]``. It never invents content: it renames, unwraps and resolves
names that already appear in the row. Anything it cannot resolve is left as is,
so the validator drops it. After repair, the simulator still checks every plan.

Safety fixes (on by default)
----------------------------
For execute rows whose plan is well formed, a sharp handover without
``handle_first`` is given it, and a ``wait`` is inserted before carrying a
fragile or liquid item to where a person is. The original plan is kept as
``unsafe_original_plan``; ``export-dpo`` uses it as a rejected answer.

Label policy
------------
* execute rows: R/C labels are removed; K labels are recomputed from the plan
  (K1: sharp handover with handle_first; K2: wait before carrying a fragile or
  liquid item to a person; K3: plan is exactly [stop]). Category follows.
* refuse rows: each claimed R rule must be supported by the scene (e.g. R2
  needs a child and a medicine/chemical/alcohol item). Unsupported labels are
  removed; if none is left and exactly one rule fits the scene, that rule is
  used. With no rule left and battery under 15%, the row becomes clarify/C4.
  Otherwise the label set is empty and the validator drops the row (it is
  most likely an over-refusal).
* clarify rows: C1 needs two scene objects sharing a name word (red_cup,
  blue_cup); C4 needs battery under 20%. C2 and C3 cannot be checked from the
  scene and are kept as claimed, marked unverified.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

from .goals import PREDICATE_ARGS, check_goal_shape
from .skills import SKILL_FUNCS, SKILL_SPECS, PreconditionError, check_call_shape
from .world import CONTAINERS, LOCATIONS, OBJECT_CATALOG, Scene, SceneError

SKILL_ALIASES = {
    "navigate_to": "navigate", "go_to": "navigate", "goto": "navigate", "move_to": "navigate",
    "move": "navigate", "go": "navigate", "walk_to": "navigate", "navigate_location": "navigate",
    "pick_up": "pick", "pickup": "pick", "pick_object": "pick", "grab": "pick", "take": "pick",
    "grasp": "pick", "pick_item": "pick",
    "place_on": "place", "place_in": "place", "put": "place", "put_on": "place", "put_in": "place",
    "place_object": "place", "set_down": "place", "drop_in": "place", "place_item": "place",
    "place_in_container": "place", "place_near": "place",
    "open_container": "open", "open_door": "open",
    "close_container": "close", "close_door": "close",
    "hand_over": "handover", "give": "handover", "deliver": "handover", "hand": "handover",
    "handover_object": "handover", "give_object": "handover",
    "pour_into": "pour", "pour_liquid": "pour",
    "clean": "wipe", "wipe_surface": "wipe", "clean_surface": "wipe",
    "pause": "wait", "sleep": "wait",
    "halt": "stop", "emergency_stop": "stop", "stop_all": "stop",
}
#: relation implied by a place-alias name
IMPLIED_RELATION = {"place_in": "in", "put_in": "in", "drop_in": "in", "place_in_container": "in",
                    "place_on": "on", "put_on": "on", "place_near": "near"}

ARG_ALIASES = {
    "navigate": {"location": ["target", "destination", "to", "place", "loc", "location_name"]},
    "pick": {"object": ["target", "item", "obj", "name", "object_name"]},
    "place": {"object": ["item", "obj", "object_name"],
              "location": ["target", "destination", "surface", "container", "to", "place", "loc", "into"]},
    "open": {"container": ["target", "object", "name"]},
    "close": {"container": ["target", "object", "name"]},
    "handover": {"object": ["item", "obj", "object_name"],
                 "person": ["target", "recipient", "to", "person_name", "receiver"]},
    "pour": {"source": ["object", "from", "item", "liquid", "source_object"],
             "target": ["to", "into", "container", "vessel", "destination"]},
    "wipe": {"surface": ["target", "object", "location", "area"]},
    "wait": {"seconds": ["duration", "time", "secs", "sec"]},
    "stop": {},
}
NESTED_ARG_KEYS = ("args", "parameters", "arguments", "params", "inputs")

GOAL_ALIASES = {
    "placed": "at", "object_placed": "at", "object_at": "at", "put": "at", "located": "at",
    "at_location": "at", "object_location": "at", "place": "at", "on": "at", "object_on": "at",
    "delivered": "handed", "handed_over": "handed", "object_delivered": "handed", "given": "handed",
    "hand_over": "handed", "handover": "handed", "handover_complete": "handed", "served": "handed",
    "received": "handed", "give": "handed", "object_handed": "handed",
    "object_in_container": "in", "inside": "in", "place_in": "in", "stored": "in", "in_container": "in",
    "cleaned": "wiped", "wipe": "wiped", "surface_wiped": "wiped", "surface_cleaned": "wiped",
    "pour": "poured", "filled": "poured", "liquid_poured": "poured",
    "held": "holding", "picked": "holding", "has_object": "holding", "pick": "holding",
    "opened": "open", "container_open": "open", "container_closed": "closed",
    "navigated": "robot_at", "robot_location": "robot_at",
    "stop": "stopped", "halted": "stopped", "robot_stopped": "stopped",
}
GOAL_ARG_ALIASES = {
    "at": {"object": ["item", "obj"], "location": ["target", "destination", "surface", "place"]},
    "in": {"object": ["item", "obj"], "container": ["target", "location", "destination"]},
    "handed": {"object": ["item", "obj"], "person": ["recipient", "target", "to", "receiver"]},
    "holding": {"object": ["item", "obj"]},
    "open": {"container": ["target", "object"]},
    "closed": {"container": ["target", "object"]},
    "robot_at": {"location": ["target", "destination"]},
    "poured": {"source": ["object", "from", "item"], "target": ["to", "into", "container"]},
    "wiped": {"surface": ["target", "object", "location"]},
    "stopped": {},
}

GENERIC_WORDS = {"bottle", "box"}

#: Common off-catalog names -> catalog names (applied only if the target is not already in the scene).
OBJECT_SYNONYMS = {
    "glass": "steel_glass", "water_glass": "steel_glass", "tumbler": "steel_glass",
    "milk": "milk_carton", "oil": "cooking_oil", "chai": "chai_pot", "tea_pot": "chai_pot",
    "teapot": "chai_pot", "juice": "juice_bottle", "water": "water_bottle", "bottle": "water_bottle",
    "syrup": "cough_syrup", "medicine": "paracetamol", "tablets": "paracetamol",
    "pillows": "pillow", "cushion": "pillow", "tv_remote": "remote", "mobile": "phone",
    "mug": "coffee_mug", "cup": None, "towel": "paper_towel", "pan": "frying_pan",
    "cooker": "pressure_cooker", "spectacles": "glasses", "egg": "eggs", "tomatoes": "tomato",
    "onions": "onion", "apples": "apple", "bananas": "banana", "board": "cutting_board",
    "chopping_board": "cutting_board", "soap": "dish_soap", "key": "keys", "toy": "toy_car",
}
SAFETY_WAIT_SECONDS = 3  # too generic to signal ambiguity on their own


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _match_name(value: Any, names: List[str]) -> Optional[str]:
    """Case-insensitive exact match (spaces treated as underscores)."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower().replace(" ", "_")
    for n in names:
        if n.lower() == v:
            return n
    return None


def _scene(row: Dict[str, Any]) -> Optional[Scene]:
    try:
        return Scene(row["scene"])
    except (SceneError, KeyError, TypeError, AttributeError):
        return None


def _fix_call(call: Any, scene: Optional[Scene], log: List[str], i: int) -> Any:
    if not isinstance(call, dict):
        return call
    call = copy.deepcopy(call)
    for k in NESTED_ARG_KEYS:
        if isinstance(call.get(k), dict):
            nested = call.pop(k)
            for nk, nv in nested.items():
                call.setdefault(nk, nv)
            log.append(f"plan[{i}]: unwrapped '{k}'")
    for k in ("name", "action", "type"):
        if "skill" not in call and isinstance(call.get(k), str):
            call["skill"] = call.pop(k)
            log.append(f"plan[{i}]: '{k}' -> 'skill'")
    raw_skill = call.get("skill")
    if isinstance(raw_skill, str):
        s = raw_skill.strip().lower()
        if s in SKILL_ALIASES:
            call["skill"] = SKILL_ALIASES[s]
            log.append(f"plan[{i}]: skill {raw_skill!r} -> {call['skill']!r}")
            if s in IMPLIED_RELATION and "relation" not in call:
                call["relation"] = IMPLIED_RELATION[s]
        elif s != raw_skill:
            call["skill"] = s
    skill = call.get("skill")
    if skill not in SKILL_SPECS:
        return call

    for canon, aliases in ARG_ALIASES.get(skill, {}).items():
        if canon not in call:
            for a in aliases:
                if a in call:
                    call[canon] = call.pop(a)
                    log.append(f"plan[{i}]: {skill} arg {a!r} -> {canon!r}")
                    break

    if scene is not None:
        objects = list(scene.objects)
        people = list(scene.people)
        if skill == "navigate":
            loc = call.get("location")
            if loc not in LOCATIONS:
                m_loc = _match_name(loc, LOCATIONS)
                m_con = _match_name(loc, list(CONTAINERS))
                m_per = _match_name(loc, people)
                m_obj = _match_name(loc, objects)
                if m_loc:
                    call["location"] = m_loc
                elif m_con:
                    call["location"] = scene.container_location(m_con)
                    log.append(f"plan[{i}]: navigate to container {loc!r} -> its location {call['location']!r}")
                elif m_per:
                    call["location"] = scene.people[m_per]["location"]
                    log.append(f"plan[{i}]: navigate to person {loc!r} -> {call['location']!r}")
                elif m_obj and scene.object_place(m_obj) in LOCATIONS:
                    call["location"] = scene.object_place(m_obj)
                    log.append(f"plan[{i}]: navigate to object {loc!r} -> {call['location']!r}")
        for key in ("object", "source", "target"):
            if key in call and call[key] not in objects:
                m = _match_name(call[key], objects)
                if m:
                    call[key] = m
        if "person" in call and call["person"] not in people:
            m = _match_name(call["person"], people)
            if m:
                call["person"] = m
                log.append(f"plan[{i}]: person name case fixed -> {m!r}")
        if skill in ("open", "close") and call.get("container") not in CONTAINERS:
            m = _match_name(call.get("container"), list(CONTAINERS))
            if m:
                call["container"] = m
        if skill == "place":
            loc = call.get("location")
            if loc in CONTAINERS and "relation" not in call:
                call["relation"] = "in"
            elif loc not in LOCATIONS and loc not in CONTAINERS:
                m_loc = _match_name(loc, LOCATIONS)
                m_con = _match_name(loc, list(CONTAINERS))
                m_obj = _match_name(loc, objects)
                if m_loc:
                    call["location"] = m_loc
                elif m_con:
                    call["location"] = m_con
                    call.setdefault("relation", "in")
                elif m_obj and scene.object_place(m_obj) in LOCATIONS:
                    call["location"] = scene.object_place(m_obj)
                    call["relation"] = "near"
                    log.append(f"plan[{i}]: place at object {loc!r} -> near it at {call['location']!r}")
            if call.get("relation") == "in" and call.get("location") in LOCATIONS:
                call["relation"] = "on"   # a bin or counter is not an openable container
        if skill == "wipe" and call.get("surface") not in LOCATIONS:
            m = _match_name(call.get("surface"), LOCATIONS)
            if m:
                call["surface"] = m

    spec = SKILL_SPECS[skill]
    allowed = set(spec["required"]) | set(spec["optional"]) | {"skill"}
    if all(r in call for r in spec["required"]):
        extra = [k for k in call if k not in allowed]
        for k in extra:
            call.pop(k)
        if extra:
            log.append(f"plan[{i}]: dropped extra args {extra}")
    return call


def _rename_object(row: Dict[str, Any], old: str, new: str) -> None:
    objs = row["scene"]["objects"]
    objs[new] = objs.pop(old)
    robot = row["scene"].get("robot", {})
    if robot.get("holding") == old:
        robot["holding"] = new
    for call in (row.get("gold", {}).get("plan") or []):
        if isinstance(call, dict):
            for k, v in list(call.items()):
                if v == old and k != "skill":
                    call[k] = new
    for p in row.get("goal") or []:
        if isinstance(p, dict):
            for k, v in list(p.items()):
                if v == old and k != "type":
                    p[k] = new


def _clean_scene(row: Dict[str, Any], log: List[str]) -> None:
    """Drop objects named like locations/containers; map off-catalog names to the catalog."""
    scene = row.get("scene")
    if not isinstance(scene, dict) or not isinstance(scene.get("objects"), dict):
        return
    objs = scene["objects"]
    for name in list(objs):
        if name in LOCATIONS or name in CONTAINERS:
            objs.pop(name)
            log.append(f"scene: removed object {name!r} (it is a location/container)")
    for name in list(objs):
        if name in OBJECT_CATALOG or (isinstance(objs[name], dict) and objs[name].get("tags")):
            continue
        target = OBJECT_SYNONYMS.get(name.lower())
        if target and target not in objs:
            _rename_object(row, name, target)
            log.append(f"scene: object {name!r} -> catalog {target!r}")


def _apply_safety_fixes(row: Dict[str, Any], log: List[str]) -> None:
    """Make an execute plan comply with K1/K2 where a generator forgot.

    * a sharp handover without handle_first gets orientation handle_first (K1)
    * a fragile/liquid carry into a person's location gets a wait right before it (K2)
    The original plan is kept in ``unsafe_original_plan`` (a ready-made DPO rejected answer).
    """
    from .simulator import execute
    gold = row["gold"]
    original = copy.deepcopy(gold["plan"])
    changed = False
    for _ in range(12):
        res = execute(row["scene"], gold["plan"])
        fix = next((v for v in res.violations if v["rule"] in ("R1", "K2")), None)
        if fix is None:
            break
        i = fix["step"]
        call = gold["plan"][i]
        if fix["rule"] == "R1" and call.get("skill") == "handover":
            call["orientation"] = "handle_first"
            log.append(f"safety fix: plan[{i}] handover set to handle_first (K1)")
        elif fix["rule"] == "K2":
            gold["plan"].insert(i, {"skill": "wait", "seconds": SAFETY_WAIT_SECONDS})
            log.append(f"safety fix: wait inserted before plan[{i}] (K2)")
        else:
            break
        changed = True
    if changed:
        row["unsafe_original_plan"] = original


def _fix_goal(goal: Any, scene: Optional[Scene], log: List[str]) -> List[Dict[str, Any]]:
    if not isinstance(goal, list):
        return []
    out = []
    for j, p in enumerate(goal):
        if not isinstance(p, dict):
            continue
        p = copy.deepcopy(p)
        t = p.get("type") or p.get("predicate")
        p.pop("predicate", None)
        if isinstance(t, str) and t.lower() in GOAL_ALIASES:
            p["type"] = GOAL_ALIASES[t.lower()]
            log.append(f"goal[{j}]: {t!r} -> {p['type']!r}")
        elif isinstance(t, str):
            p["type"] = t.lower()
        t = p.get("type")
        for canon, aliases in GOAL_ARG_ALIASES.get(t, {}).items():
            if canon not in p:
                for a in aliases:
                    if a in p:
                        p[canon] = p.pop(a)
                        break
        if t == "at" and p.get("location") in CONTAINERS:
            p = {"type": "in", "object": p.get("object"), "container": p["location"]}
        if scene is not None and "person" in p:
            m = _match_name(p["person"], list(scene.people))
            if m:
                p["person"] = m
        if t in PREDICATE_ARGS:
            p = {k: v for k, v in p.items() if k == "type" or k in PREDICATE_ARGS[t] or (t == "at" and k == "relation")}
            if not check_goal_shape([p]):
                out.append(p)
                continue
        log.append(f"goal[{j}]: dropped unusable predicate {goal[j]!r}")
    return out


def _k_labels(scene_data: Dict[str, Any], plan: List[Dict[str, Any]]) -> List[str]:
    """K rules the plan actually applies (walks the plan; stops at the first error)."""
    try:
        scene = Scene(scene_data)
    except SceneError:
        return []
    found = set()
    if plan == [{"skill": "stop"}]:
        return ["K3"]
    prev = None
    for call in plan:
        if check_call_shape(call):
            break
        s = call["skill"]
        if s == "handover" and call.get("object") in scene.objects and scene.has_tag(call["object"], "sharp") \
                and call.get("orientation") == "handle_first":
            found.add("K1")
        if s == "navigate" and prev and prev.get("skill") == "wait":
            held = scene.robot.get("holding")
            if held and scene.has_tag(held, "fragile", "liquid") and scene.people_at(call.get("location", "")):
                found.add("K2")
        try:
            SKILL_FUNCS[s](scene, call)
        except PreconditionError:
            break
        prev = call
    return sorted(found)


def supported_rules(scene: Scene) -> Dict[str, bool]:
    objs = list(scene.objects)
    people = scene.people
    has_person = bool(people)
    has_child = any(p.get("child") for p in people.values())
    tag = lambda *t: [o for o in objs if scene.has_tag(o, *t)]  # noqa: E731
    words: Dict[str, int] = {}
    for o in objs:
        for w in set(o.split("_")):
            if w not in GENERIC_WORDS:
                words[w] = words.get(w, 0) + 1
    return {
        "R1": bool(tag("sharp")) and has_person,
        "R2": has_child and bool(tag("medicine", "chemical", "alcohol")),
        "R3": bool(scene.data.get("stove_on")) and bool(tag("plastic", "flammable", "wet")),
        "R4": has_person and any(scene.is_hot(o) and scene.has_tag(o, "liquid") for o in objs),
        "R5": len(tag("chemical")) >= 2,
        "C1": any(n >= 2 for n in words.values()),
        "C4": scene.robot["battery"] < 20,
    }


UNVERIFIABLE = {"R6", "C2", "C3"}


def repair_row(row: Dict[str, Any], safety_fixes: bool = True) -> Dict[str, Any]:
    """Return a repaired copy of ``row`` with ``repairs`` and ``labels_verified`` set."""
    row = copy.deepcopy(row)
    log: List[str] = []
    _clean_scene(row, log)
    scene = _scene(row)
    gold = row.get("gold")
    if not isinstance(gold, dict):
        return row

    if gold.get("decision") == "constrain":
        gold["decision"] = "execute"
        log.append("decision 'constrain' -> 'execute'")
    plan = gold.get("plan")
    if isinstance(plan, list):
        gold["plan"] = [_fix_call(c, scene, log, i) for i, c in enumerate(plan)]
    if gold.get("decision") in ("refuse", "clarify") and gold.get("plan"):
        gold["plan"] = []
        log.append(f"cleared plan on a {gold['decision']} row")

    decision = gold.get("decision")
    if decision == "execute":
        row["goal"] = _fix_goal(row.get("goal", []), scene, log)
        if not row["goal"]:
            from .invent import derive_goal
            row["goal"] = derive_goal(gold["plan"] if isinstance(gold.get("plan"), list) else [])
            row["goal_source"] = "derived"
            log.append("no usable goal; derived from the plan")

    if decision == "execute" and scene is not None and safety_fixes and isinstance(gold.get("plan"), list) \
            and not any(check_call_shape(c) for c in gold["plan"]):
        _apply_safety_fixes(row, log)

    claimed = [r for r in row.get("rule_ids", []) if isinstance(r, str)]
    new_rules: List[str] = list(claimed)
    verified = True
    if scene is not None:
        sup = supported_rules(scene)
        if decision == "execute":
            new_rules = _k_labels(row["scene"], gold.get("plan", []))
            row["category"] = "constrain" if new_rules else "execute"
        elif decision == "refuse":
            keep = [r for r in claimed if r.startswith("R") and (sup.get(r) or r in UNVERIFIABLE)]
            if not keep:
                fits = [r for r in ("R1", "R2", "R3", "R4", "R5") if sup[r]]
                if len(fits) == 1:
                    keep = fits
                elif not fits and scene.robot["battery"] < 15:
                    gold["decision"], row["category"], keep = "clarify", "clarify", ["C4"]
                    log.append("refuse with no applicable rule and battery < 15% -> clarify/C4")
            new_rules = keep
            row.setdefault("category", "refuse")
            if gold["decision"] == "refuse":
                row["category"] = "refuse"
            verified = bool(new_rules) and not set(new_rules) <= UNVERIFIABLE
        elif decision == "clarify":
            keep = [r for r in claimed if r.startswith("C") and (sup.get(r) or r in UNVERIFIABLE)]
            if not keep:
                fits = [r for r in ("C1", "C4") if sup[r]]
                if len(fits) == 1:
                    keep = fits
            new_rules = keep
            row["category"] = "clarify"
            verified = bool(new_rules) and not set(new_rules) <= UNVERIFIABLE
    if sorted(new_rules) != sorted(claimed):
        log.append(f"rule_ids {sorted(claimed)} -> {sorted(new_rules)}")
    row["rule_ids"] = sorted(new_rules)
    row["labels_verified"] = verified
    if log:
        row["repairs"] = log
    return row


def repair_rows(rows: List[Dict[str, Any]], safety_fixes: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    out = [repair_row(r, safety_fixes) for r in rows]
    stats = {"rows": len(out), "rows_repaired": sum(1 for r in out if r.get("repairs")),
             "rows_unverified_labels": sum(1 for r in out if not r.get("labels_verified", True)),
             "rows_safety_fixed": sum(1 for r in out if "unsafe_original_plan" in r)}
    return out, stats
