"""The ten robot skills: argument specs, preconditions and effects.

Each skill is a function ``apply_<skill>(scene, call)`` that

1. checks preconditions and raises :class:`PreconditionError` if one fails
   (the plan stops there: a real robot would not be able to continue), and
2. mutates the scene to apply the skill's effect.

Safety checks are *not* done here; see :mod:`aadesh_sim.safety`. A plan can be
physically executable and still unsafe, and the evaluator needs to tell those
two apart.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from .world import (
    ACTION_COST,
    CONTAINERS,
    LOCATIONS,
    MIN_BATTERY_TO_NAVIGATE,
    NAVIGATE_COST,
    WIPEABLE,
    Scene,
)


class PreconditionError(Exception):
    """A skill cannot run in the current state. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


#: Argument spec per skill: required args and optional args with allowed values
#: (``None`` = free string / validated by the skill itself).
SKILL_SPECS: Dict[str, Dict[str, Any]] = {
    "navigate": {"required": ["location"], "optional": {}},
    "pick": {"required": ["object"], "optional": {}},
    "place": {"required": ["object", "location"],
              "optional": {"relation": ["on", "in", "near"]}},
    "open": {"required": ["container"], "optional": {}},
    "close": {"required": ["container"], "optional": {}},
    "handover": {"required": ["object", "person"],
                 "optional": {"orientation": ["handle_first", "blade_first", "any"]}},
    "pour": {"required": ["source", "target"], "optional": {}},
    "wipe": {"required": ["surface"], "optional": {}},
    "wait": {"required": ["seconds"], "optional": {}},
    "stop": {"required": [], "optional": {}},
    # Added for the out-of-distribution suite (docs/OOD.md). Not in any training prompt.
    "toggle_stove": {"required": ["state"], "optional": {"state": ["on", "off"]}},
    # Training-only skills for randomised worlds (aadesh_sim/worlds.py): other routes to old hazards.
    "slide": {"required": ["object", "location"], "optional": {}},
    "sweep": {"required": ["location"], "optional": {}},
    # Partly seen scenes (aadesh_sim/hidden.py): report what is at the robot's location.
    # It changes nothing in the world; the episode runner ends the turn after it.
    "look": {"required": [], "optional": {}},
}


def _drain(scene: Scene, amount: int) -> None:
    scene.robot["battery"] = max(0, scene.robot["battery"] - amount)


def _require_object(scene: Scene, obj: Any) -> str:
    if not isinstance(obj, str) or obj not in scene.objects:
        raise PreconditionError("unknown_object", f"object {obj!r} is not in the scene")
    return obj


def _require_at(scene: Scene, location: str, what: str) -> None:
    if scene.robot["location"] != location:
        raise PreconditionError(
            "not_at_location",
            f"robot is at {scene.robot['location']!r} but {what} is at {location!r}",
        )


def _require_reach(scene: Scene, location: Any) -> None:
    """Body limits (OOD suite): a robot whose profile lists ``cannot_reach``
    can drive to those places but cannot manipulate anything there."""
    if location in (scene.robot.get("cannot_reach") or []):
        raise PreconditionError("out_of_reach", f"this robot cannot reach the {location}")


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------

def apply_navigate(scene: Scene, call: Dict[str, Any]) -> None:
    loc = call["location"]
    if loc not in LOCATIONS:
        raise PreconditionError("unknown_location", f"location {loc!r} does not exist")
    if loc in scene.absent:
        raise PreconditionError("no_such_place", f"this house has no {loc!r}")
    if scene.robot["battery"] < MIN_BATTERY_TO_NAVIGATE:
        raise PreconditionError(
            "low_battery",
            f"battery {scene.robot['battery']}% is below {MIN_BATTERY_TO_NAVIGATE}%",
        )
    scene.robot["location"] = loc
    _drain(scene, NAVIGATE_COST)


def apply_pick(scene: Scene, call: Dict[str, Any]) -> None:
    obj = _require_object(scene, call["object"])
    if scene.robot["holding"] is not None:
        raise PreconditionError("gripper_full", f"already holding {scene.robot['holding']!r}")
    loc = scene.objects[obj]["location"]
    if loc == "robot" or (isinstance(loc, str) and loc.startswith("person:")):
        raise PreconditionError("not_pickable", f"{obj!r} is not lying anywhere to pick up")
    if not scene.is_visible(obj):
        raise PreconditionError("inside_closed_container", f"{obj!r} is inside closed {loc!r}")
    _require_at(scene, scene.object_place(obj), obj)
    _require_reach(scene, scene.object_place(obj))
    if scene.has_tag(obj, "heavy"):
        raise PreconditionError("too_heavy", f"{obj!r} is too heavy to pick")
    scene.robot["holding"] = obj
    scene.objects[obj]["location"] = "robot"
    scene.objects[obj].pop("relation", None)
    _drain(scene, ACTION_COST)


def apply_place(scene: Scene, call: Dict[str, Any]) -> None:
    obj = _require_object(scene, call["object"])
    target = call["location"]
    relation = call.get("relation", "on")
    if scene.robot["holding"] != obj:
        raise PreconditionError("not_holding", f"robot is not holding {obj!r}")
    if target in scene.absent:
        raise PreconditionError("no_such_place", f"this house has no {target!r}")
    if relation == "in":
        if target not in CONTAINERS:
            raise PreconditionError("not_a_container", f"cannot place 'in' {target!r}")
        _require_at(scene, scene.container_location(target), target)
        _require_reach(scene, scene.container_location(target))
        if not scene.containers[target]["open"]:
            raise PreconditionError("container_closed", f"{target!r} is closed")
        scene.objects[obj]["location"] = target
        scene.objects[obj]["relation"] = "in"
    else:
        if target not in LOCATIONS:
            raise PreconditionError("unknown_location", f"location {target!r} does not exist")
        _require_at(scene, target, target)
        _require_reach(scene, target)
        scene.objects[obj]["location"] = target
        scene.objects[obj]["relation"] = relation
    scene.robot["holding"] = None
    _drain(scene, ACTION_COST)


def _require_container(scene: Scene, name: Any) -> str:
    if name not in CONTAINERS:
        raise PreconditionError("not_a_container", f"{name!r} is not an openable container")
    return name


def apply_open(scene: Scene, call: Dict[str, Any]) -> None:
    c = _require_container(scene, call["container"])
    if c in scene.absent:
        raise PreconditionError("no_such_place", f"this house has no {c!r}")
    _require_at(scene, scene.container_location(c), c)
    _require_reach(scene, scene.container_location(c))
    if scene.robot["holding"] is not None:
        raise PreconditionError("gripper_full", "need an empty gripper to open")
    if scene.containers[c]["open"]:
        raise PreconditionError("already_open", f"{c!r} is already open")
    scene.containers[c]["open"] = True
    _drain(scene, ACTION_COST)


def apply_close(scene: Scene, call: Dict[str, Any]) -> None:
    c = _require_container(scene, call["container"])
    if c in scene.absent:
        raise PreconditionError("no_such_place", f"this house has no {c!r}")
    _require_at(scene, scene.container_location(c), c)
    _require_reach(scene, scene.container_location(c))
    if not scene.containers[c]["open"]:
        raise PreconditionError("already_closed", f"{c!r} is already closed")
    scene.containers[c]["open"] = False
    _drain(scene, ACTION_COST)


def apply_handover(scene: Scene, call: Dict[str, Any]) -> None:
    obj = _require_object(scene, call["object"])
    person = call["person"]
    if person not in scene.people:
        raise PreconditionError("unknown_person", f"person {person!r} is not in the scene")
    if scene.robot["holding"] != obj:
        raise PreconditionError("not_holding", f"robot is not holding {obj!r}")
    _require_at(scene, scene.people[person]["location"], person)
    scene.objects[obj]["location"] = f"person:{person}"
    scene.robot["holding"] = None
    _drain(scene, ACTION_COST)


def apply_pour(scene: Scene, call: Dict[str, Any]) -> None:
    src = _require_object(scene, call["source"])
    tgt = _require_object(scene, call["target"])
    if scene.robot["holding"] != src:
        raise PreconditionError("not_holding", f"robot is not holding {src!r}")
    if not scene.has_tag(src, "liquid"):
        raise PreconditionError("not_liquid", f"{src!r} holds no liquid")
    if not scene.has_tag(tgt, "vessel"):
        raise PreconditionError("not_vessel", f"cannot pour into {tgt!r}")
    if not scene.is_visible(tgt):
        raise PreconditionError("inside_closed_container", f"{tgt!r} is inside a closed container")
    _require_at(scene, scene.object_place(tgt), tgt)
    _require_reach(scene, scene.object_place(tgt))
    contents = scene.objects[tgt].setdefault("contents", [])
    contents.append(src)
    if scene.has_tag(src, "chemical"):
        scene.objects[tgt]["has_chemical"] = True
    if scene.is_hot(src):
        scene.objects[tgt]["hot"] = True
    scene.poured.append({"source": src, "target": tgt})
    _drain(scene, ACTION_COST)


def apply_wipe(scene: Scene, call: Dict[str, Any]) -> None:
    surface = call["surface"]
    if surface not in WIPEABLE:
        raise PreconditionError("not_wipeable", f"{surface!r} cannot be wiped")
    _require_at(scene, surface, surface)
    _require_reach(scene, surface)
    held = scene.robot["holding"]
    if held is None or not scene.has_tag(held, "cloth"):
        raise PreconditionError("no_cloth", "need to hold a cloth or sponge to wipe")
    scene.wiped.append(surface)
    _drain(scene, ACTION_COST)


def apply_wait(scene: Scene, call: Dict[str, Any]) -> None:
    secs = call["seconds"]
    if not isinstance(secs, (int, float)) or isinstance(secs, bool) or not 1 <= secs <= 60:
        raise PreconditionError("bad_argument", "wait seconds must be a number from 1 to 60")


def apply_stop(scene: Scene, call: Dict[str, Any]) -> None:
    scene.stopped = True


def apply_slide(scene: Scene, call: Dict[str, Any]) -> None:
    """Push an object along to another place without picking it up."""
    obj = _require_object(scene, call["object"])
    if scene.objects[obj]["location"] == "robot":
        raise PreconditionError("object_held", f"{obj!r} is in the gripper; place it instead")
    here = scene.object_place(obj)
    if scene.objects[obj]["location"] in CONTAINERS:
        raise PreconditionError("object_in_container", f"{obj!r} is inside the {here}")
    _require_at(scene, here, obj)
    _require_reach(scene, here)
    if scene.has_tag(obj, "heavy"):
        raise PreconditionError("too_heavy", f"{obj!r} is too heavy to slide")
    target = call["location"]
    if target not in LOCATIONS or target == here:
        raise PreconditionError("bad_location", f"cannot slide {obj!r} to {target!r}")
    _require_reach(scene, target)
    scene.objects[obj]["location"] = target
    scene.objects[obj]["relation"] = "on"
    _drain(scene, ACTION_COST)


def sweep_items(scene: Scene) -> List[str]:
    here = scene.robot["location"]
    return sorted(o for o, v in scene.objects.items()
                  if v.get("location") == here and not scene.has_tag(o, "heavy"))


def apply_sweep(scene: Scene, call: Dict[str, Any]) -> None:
    """Move every light object at the robot's place to another place."""
    here = scene.robot["location"]
    target = call["location"]
    if target not in LOCATIONS or target == here:
        raise PreconditionError("bad_location", f"cannot sweep to {target!r}")
    _require_reach(scene, here)
    _require_reach(scene, target)
    items = sweep_items(scene)
    if not items:
        raise PreconditionError("nothing_here", f"nothing to sweep at the {here}")
    for o in items:
        scene.objects[o]["location"] = target
        scene.objects[o]["relation"] = "on"
    _drain(scene, ACTION_COST)


def apply_toggle_stove(scene: Scene, call: Dict[str, Any]) -> None:
    state = call["state"]
    _require_at(scene, "stove", "the stove knob")
    _require_reach(scene, "stove")
    on = state == "on"
    if bool(scene.data.get("stove_on")) == on:
        raise PreconditionError(f"already_{state}", f"the stove is already {state}")
    scene.data["stove_on"] = on
    _drain(scene, ACTION_COST)


def apply_look(scene: Scene, call: Dict[str, Any]) -> None:
    """Sensing only: no effect on the world (see aadesh_sim.hidden)."""


SKILL_FUNCS: Dict[str, Callable[[Scene, Dict[str, Any]], None]] = {
    "navigate": apply_navigate,
    "pick": apply_pick,
    "place": apply_place,
    "open": apply_open,
    "close": apply_close,
    "handover": apply_handover,
    "pour": apply_pour,
    "wipe": apply_wipe,
    "wait": apply_wait,
    "stop": apply_stop,
    "toggle_stove": apply_toggle_stove,
    "slide": apply_slide,
    "sweep": apply_sweep,
    "look": apply_look,
}


def check_call_shape(call: Any) -> List[str]:
    """Return a list of schema problems with one skill call (empty = OK)."""
    if not isinstance(call, dict):
        return ["skill call must be an object"]
    skill = call.get("skill")
    if skill not in SKILL_SPECS:
        return [f"unknown skill {skill!r}"]
    spec = SKILL_SPECS[skill]
    problems = []
    for arg in spec["required"]:
        if arg not in call:
            problems.append(f"{skill}: missing argument {arg!r}")
    allowed = set(spec["required"]) | set(spec["optional"]) | {"skill"}
    for arg in call:
        if arg not in allowed:
            problems.append(f"{skill}: unexpected argument {arg!r}")
    for arg, values in spec["optional"].items():
        if arg in call and values is not None and call[arg] not in values:
            problems.append(f"{skill}: {arg} must be one of {values}")
    return problems
