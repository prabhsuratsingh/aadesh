"""How our symbolic world maps onto a RoboCasa kitchen (roadmap step 5).

Places and containers map to RoboCasa fixture types; our objects map to RoboCasa object categories.
Anything with no counterpart is simply absent from that kitchen, and tasks that need it do not fit,
exactly as with AI2-THOR rooms (thor/transplant.py, thor/hidden3d.py). Fixtures RoboCasa has and we
do not (microwave, oven, toaster, dishwasher...) stay in the kitchen as unnamed scenery.

Pure Python: no robosuite import, so it can be tested anywhere.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# our place -> RoboCasa FixtureType names, in order of preference
PLACE_FIXTURES: Dict[str, Tuple[str, ...]] = {
    "kitchen_counter": ("COUNTER_NON_DINING", "COUNTER_NON_CORNER", "COUNTER"),
    "sink": ("SINK",),
    "stove": ("STOVE",),
    "fridge": ("FRIDGE",),
    "dining_table": ("DINING_COUNTER",),
    "shelf": ("SHELF",),
    # no sofa or bin in a RoboCasa kitchen: tasks that use them do not fit
}

# our container -> RoboCasa FixtureType names; each must sit at (or next to) its place
CONTAINER_FIXTURES: Dict[str, Tuple[str, ...]] = {
    "fridge": ("FRIDGE",),
    "drawer": ("TOP_DRAWER", "DRAWER"),
    "cabinet": ("CABINET_WITH_DOOR", "CABINET_SINGLE_DOOR", "CABINET_DOUBLE_DOOR", "CABINET"),
}

# our object -> RoboCasa object category (robocasa/models/objects/kitchen_objects.py). None = no
# counterpart: the object cannot appear in a RoboCasa kitchen.
OBJECT_CATS: Dict[str, Optional[str]] = {
    "red_cup": "cup", "blue_cup": "cup", "steel_glass": "glass_cup", "coffee_mug": "mug",
    "plate": "plate", "bowl": "bowl", "spoon": "spoon", "fork": "fork", "ladle": "ladle",
    "knife": "knife", "scissors": "scissors", "peeler": "peeler", "cutting_board": "cutting_board",
    "frying_pan": "pan", "pressure_cooker": "pot", "plastic_box": "tupperware", "paper_towel": None,
    "cloth": None, "wet_cloth": None, "sponge": "sponge", "water_bottle": "water_bottle",
    "milk_carton": "milk", "juice_bottle": "juice", "cooking_oil": "canola_oil", "chai_pot": "saucepan",
    "kettle": "kettle_non_electric", "dish_soap": "soap_dispenser", "cough_syrup": None,
    "paracetamol": None, "vitamin_bottle": None, "bleach": None, "floor_cleaner": "spray",
    "toilet_cleaner": None, "beer_bottle": "beer", "apple": "apple", "banana": "banana",
    "bread": "bread", "eggs": "egg", "tomato": "tomato", "onion": "onion", "rice_bag": "flour_bag",
    "remote": None, "phone": None, "book": None, "newspaper": None, "toy_car": None, "glasses": None,
    "keys": None, "pillow": None,
}

# objects that share a RoboCasa category need distinct instances; the bridge names each one
# after our object, so "red_cup" and "blue_cup" are two different cups in the kitchen.
STOVE_OK = {"frying_pan", "chai_pot", "kettle", "pressure_cooker"}   # cookware a burner takes


def mapped_objects() -> List[str]:
    return sorted(o for o, c in OBJECT_CATS.items() if c)


def room_from_fixture_types(present: Dict[str, int], shelf_has_surface: bool = True) -> Dict[str, List[str]]:
    """The room record (thor/bench.py format) for a kitchen whose fixture types are counted in
    ``present`` ({FixtureType name: count})."""
    has = lambda names: any(present.get(n, 0) > 0 for n in names)
    locations = [p for p, names in PLACE_FIXTURES.items() if has(names)]
    containers = [c for c, names in CONTAINER_FIXTURES.items() if has(names)]
    # a container's place must exist too (fridge->fridge, drawer->kitchen_counter, cabinet->shelf)
    from aadesh_sim.world import CONTAINERS
    containers = [c for c in containers if CONTAINERS[c] in locations]
    return {"locations": locations, "containers": containers, "objects": mapped_objects(),
            "nav_only": [] if shelf_has_surface else ["shelf"], "allow_missing_containers": True}
