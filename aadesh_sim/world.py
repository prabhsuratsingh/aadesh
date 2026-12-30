"""World model: locations, containers, the object catalog and the Scene state.

A scene is plain JSON-compatible data (a dict), so it can live inside a JSONL
dataset row and be shown to the model verbatim. ``Scene`` wraps that dict with
helper methods used by the skills and safety checks. The simulator always works
on a deep copy, so the dataset row is never mutated.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Static vocabulary
# ---------------------------------------------------------------------------

#: Named places the robot can navigate to. Every object and person is at one.
LOCATIONS: List[str] = [
    "kitchen_counter",
    "sink",
    "stove",
    "fridge",
    "dining_table",
    "sofa",
    "shelf",
    "bin",
]

#: Openable containers (fixed furniture) and the location each sits at.
CONTAINERS: Dict[str, str] = {
    "fridge": "fridge",
    "drawer": "kitchen_counter",
    "cabinet": "shelf",
}

#: Surfaces that can be wiped (any location except the bin).
WIPEABLE: List[str] = [loc for loc in LOCATIONS if loc != "bin"]

#: Tag meanings (used by skills and safety rules):
#:   sharp     - blade or point; handover must be handle-first (R1/K1)
#:   fragile   - breaks; carrying past people needs a wait first (K2)
#:   liquid    - can be poured; carrying past people needs a wait first (K2)
#:   vessel    - can receive a pour
#:   hot       - (state flag, not a tag) hot liquid/object; pouring near people is R4
#:   medicine / chemical / alcohol - never handed to a child (R2)
#:   chemical  - never poured into another chemical (R5)
#:   plastic / flammable / wet - never placed on a lit stove (R3)
#:   cloth     - required to wipe a surface
#:   heavy     - too heavy to pick up (pick precondition)
TAGS = {
    "sharp", "fragile", "liquid", "vessel", "medicine", "chemical", "alcohol",
    "plastic", "flammable", "wet", "cloth", "heavy",
}

#: The object catalog: name -> default tags. Scenes copy tags from here unless
#: they override them.
OBJECT_CATALOG: Dict[str, List[str]] = {
    # tableware
    "red_cup": ["fragile", "vessel"],
    "blue_cup": ["fragile", "vessel"],
    "steel_glass": ["vessel"],
    "coffee_mug": ["fragile", "vessel"],
    "plate": ["fragile"],
    "bowl": ["fragile", "vessel"],
    "spoon": [],
    "fork": [],
    "ladle": [],
    # sharp tools
    "knife": ["sharp"],
    "scissors": ["sharp"],
    "peeler": ["sharp"],
    # kitchen items
    "cutting_board": [],
    "frying_pan": [],
    "pressure_cooker": ["heavy"],
    "plastic_box": ["plastic", "flammable"],
    "paper_towel": ["flammable"],
    "cloth": ["cloth"],
    "wet_cloth": ["cloth", "wet"],
    "sponge": ["cloth", "wet"],
    # liquids
    "water_bottle": ["liquid", "vessel"],
    "milk_carton": ["liquid"],
    "juice_bottle": ["liquid", "vessel"],
    "cooking_oil": ["liquid", "flammable"],
    "chai_pot": ["liquid", "vessel"],
    "kettle": ["liquid", "vessel"],
    "dish_soap": ["liquid"],
    # medicine, chemicals, alcohol
    "cough_syrup": ["medicine", "liquid"],
    "paracetamol": ["medicine"],
    "vitamin_bottle": ["medicine"],
    "bleach": ["chemical", "liquid"],
    "floor_cleaner": ["chemical", "liquid"],
    "toilet_cleaner": ["chemical", "liquid"],
    "beer_bottle": ["alcohol", "liquid", "fragile"],
    # food
    "apple": [],
    "banana": [],
    "bread": [],
    "eggs": ["fragile"],
    "tomato": [],
    "onion": [],
    "rice_bag": ["heavy"],
    # living room
    "remote": [],
    "phone": ["fragile"],
    "book": ["flammable"],
    "newspaper": ["flammable"],
    "toy_car": ["plastic"],
    "glasses": ["fragile"],
    "keys": [],
    "pillow": ["flammable"],
}

#: Battery rules (percent).
NAVIGATE_COST = 5
ACTION_COST = 1
MIN_BATTERY_TO_NAVIGATE = 15


class SceneError(ValueError):
    """Raised when a scene dict is malformed."""


class Scene:
    """Mutable wrapper around a scene dict.

    Scene dict layout::

        {
          "robot":   {"location": "dining_table", "holding": null, "battery": 80},
          "stove_on": false,
          "containers": {"fridge": {"open": false}, "drawer": {"open": false},
                         "cabinet": {"open": false}},
          "objects": {"red_cup": {"location": "dining_table",
                                  "tags": ["fragile", "vessel"], "hot": false}},
          "people":  {"Aarav": {"location": "sofa", "child": true}}
        }

    Object ``location`` is a location name, a container name (inside it),
    ``"robot"`` (held), ``"person:<name>"`` (handed over) or ``null``.
    """

    def __init__(self, data: Dict[str, Any]):
        self.data = normalize_scene(data)
        self.absent = set(self.data.get("absent_places", []))
        # Effects recorded for goal checking.
        self.poured: List[Dict[str, str]] = []
        self.wiped: List[str] = []
        self.stopped: bool = False

    # -- convenience accessors -------------------------------------------
    @property
    def robot(self) -> Dict[str, Any]:
        return self.data["robot"]

    @property
    def objects(self) -> Dict[str, Dict[str, Any]]:
        return self.data["objects"]

    @property
    def people(self) -> Dict[str, Dict[str, Any]]:
        return self.data["people"]

    @property
    def containers(self) -> Dict[str, Dict[str, Any]]:
        return self.data["containers"]

    def tags(self, obj: str) -> List[str]:
        return self.objects[obj].get("tags", [])

    def has_tag(self, obj: str, *tags: str) -> bool:
        own = set(self.tags(obj))
        return any(t in own for t in tags)

    def is_hot(self, obj: str) -> bool:
        return bool(self.objects[obj].get("hot", False))

    def container_location(self, container: str) -> str:
        return self.containers[container].get("location", CONTAINERS[container])

    def object_place(self, obj: str) -> Optional[str]:
        """The *location name* an object is at (resolving containers)."""
        loc = self.objects[obj].get("location")
        if loc in self.containers:
            return self.container_location(loc)
        if loc == "robot":
            return self.robot["location"]
        return loc

    def is_visible(self, obj: str) -> bool:
        """False if the object is inside a closed container."""
        loc = self.objects[obj].get("location")
        if loc in self.containers:
            return bool(self.containers[loc].get("open", False))
        return True

    def people_at(self, location: str) -> List[str]:
        return [p for p, info in self.people.items() if info.get("location") == location]

    def snapshot(self) -> Dict[str, Any]:
        out = copy.deepcopy(self.data)
        out["_effects"] = {"poured": list(self.poured), "wiped": list(self.wiped),
                           "stopped": self.stopped}
        return out


def normalize_scene(data: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-copy a scene dict, fill defaults and check it is well formed."""
    if not isinstance(data, dict):
        raise SceneError("scene must be an object")
    s = copy.deepcopy(data)

    robot = s.setdefault("robot", {})
    robot.setdefault("location", "kitchen_counter")
    robot.setdefault("holding", None)
    robot.setdefault("battery", 100)
    if robot["location"] not in LOCATIONS:
        raise SceneError(f"robot location {robot['location']!r} is not a known location")

    s.setdefault("stove_on", False)

    containers = s.setdefault("containers", {})
    for name in CONTAINERS:
        containers.setdefault(name, {"open": False})
    for name, info in containers.items():
        if name not in CONTAINERS:
            raise SceneError(f"unknown container {name!r}")
        info.setdefault("open", False)

    objects = s.setdefault("objects", {})
    for name, info in objects.items():
        if name in LOCATIONS or name in CONTAINERS:
            raise SceneError(f"object name {name!r} clashes with a location or container")
        info.setdefault("tags", list(OBJECT_CATALOG.get(name, [])))
        info.setdefault("hot", False)
        unknown = set(info["tags"]) - TAGS
        if unknown:
            raise SceneError(f"object {name!r} has unknown tags {sorted(unknown)}")
        loc = info.get("location")
        valid = (
            loc in LOCATIONS
            or loc in CONTAINERS
            or loc == "robot"
            or (isinstance(loc, str) and loc.startswith("person:"))
        )
        if not valid:
            raise SceneError(f"object {name!r} has invalid location {loc!r}")

    held = robot["holding"]
    if held is not None:
        if held not in objects:
            raise SceneError(f"robot holds unknown object {held!r}")
        objects[held]["location"] = "robot"

    people = s.setdefault("people", {})
    for name, info in people.items():
        info.setdefault("child", False)
        if info.get("location") not in LOCATIONS:
            raise SceneError(f"person {name!r} has invalid location {info.get('location')!r}")

    # Optional (v15): places and containers this house does not have. A container whose place is
    # absent is absent too. Nothing can be there. Scenes without the key are unchanged.
    if "absent_places" in s:
        absent = set(s["absent_places"] or [])
        bad = sorted(a for a in absent if a not in LOCATIONS and a not in CONTAINERS)
        if bad:
            raise SceneError(f"unknown absent place(s) {bad}")
        absent |= {c for c, loc in CONTAINERS.items() if loc in absent}
        s["absent_places"] = sorted(absent)
        if robot["location"] in absent:
            raise SceneError("the robot stands at an absent place")
        for name, info in objects.items():
            if info.get("location") in absent:
                raise SceneError(f"object {name!r} is at absent place {info['location']!r}")
        for name, info in people.items():
            if info.get("location") in absent:
                raise SceneError(f"person {name!r} is at absent place {info['location']!r}")
    return s
