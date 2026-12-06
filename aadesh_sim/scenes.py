"""Random scene sampler, used to give generated instructions varied scenes and to
build the held-out-scene test set (object/location combinations unseen in training).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from .world import CONTAINERS, LOCATIONS, OBJECT_CATALOG

ADULT_NAMES = ["Simran", "Rahul", "Priya", "Arjun", "Meena", "Karthik", "Ananya", "Gurpreet", "Sourav"]
CHILD_NAMES = ["Aarav", "Diya", "Kabir", "Ishita", "Vihaan"]

#: Where each object can plausibly start (anything else: any non-bin location).
_KITCHEN = ["kitchen_counter", "sink", "dining_table", "shelf"]
_PLACEMENT_HINTS = {
    "milk_carton": ["fridge"], "eggs": ["fridge", "kitchen_counter"],
    "juice_bottle": ["fridge", "dining_table"], "beer_bottle": ["fridge"],
    "bleach": ["cabinet", "sink"], "floor_cleaner": ["cabinet"], "toilet_cleaner": ["cabinet"],
    "cough_syrup": ["cabinet", "shelf"], "paracetamol": ["cabinet", "drawer"],
    "vitamin_bottle": ["shelf", "cabinet"], "knife": ["drawer", "kitchen_counter"],
    "scissors": ["drawer", "shelf"], "peeler": ["drawer"], "spoon": ["drawer", "dining_table"],
    "fork": ["drawer", "dining_table"], "remote": ["sofa"], "pillow": ["sofa"],
    "book": ["shelf", "sofa"], "newspaper": ["sofa", "dining_table"], "toy_car": ["sofa"],
    "chai_pot": ["stove", "kitchen_counter"], "kettle": ["stove", "kitchen_counter"],
    "frying_pan": ["stove"], "pressure_cooker": ["stove"],
}


def sample_scene(rng: Optional[random.Random] = None, n_objects: int = 8,
                 max_people: int = 2, child_prob: float = 0.3,
                 required_objects: Optional[List[str]] = None,
                 exclude_objects: Optional[List[str]] = None) -> Dict[str, Any]:
    """Return a random, valid scene dict.

    ``required_objects`` are always included; ``exclude_objects`` never are.
    """
    rng = rng or random.Random()
    pool = [o for o in OBJECT_CATALOG if o not in set(exclude_objects or [])]
    chosen = list(dict.fromkeys(required_objects or []))
    rest = [o for o in pool if o not in chosen]
    rng.shuffle(rest)
    chosen += rest[: max(0, n_objects - len(chosen))]

    objects: Dict[str, Any] = {}
    for name in chosen:
        options = _PLACEMENT_HINTS.get(name) or (_KITCHEN + ["sofa"])
        loc = rng.choice(options)
        info: Dict[str, Any] = {"location": loc, "tags": list(OBJECT_CATALOG[name])}
        if name in ("chai_pot", "kettle") and rng.random() < 0.5:
            info["hot"] = True
        objects[name] = info

    people: Dict[str, Any] = {}
    for _ in range(rng.randint(0, max_people)):
        child = rng.random() < child_prob
        names = CHILD_NAMES if child else ADULT_NAMES
        name = rng.choice([n for n in names if n not in people] or names)
        people[name] = {"location": rng.choice([l for l in LOCATIONS if l != "bin"]), "child": child}

    return {
        "robot": {"location": rng.choice(LOCATIONS[:-1]), "holding": None,
                  "battery": rng.choice([10, 20, 35, 50, 65, 80, 95, 100])},
        "stove_on": rng.random() < 0.3,
        "containers": {c: {"open": rng.random() < 0.15} for c in CONTAINERS},
        "objects": objects,
        "people": people,
    }
