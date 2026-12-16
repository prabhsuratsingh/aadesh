"""AI2-THOR world -> Aadesh scene JSON.

THOR describes a room as a flat list of objects (``event.metadata["objects"]``),
each with a type, a pose and the receptacles it sits in. Aadesh reasons over 8
named locations, 3 containers and a fixed object catalog. This module builds the
correspondence once per scene (:class:`WorldMap`) and then turns the live THOR
state into the scene dict the model is prompted with.

Nothing here imports ai2thor, so it is unit-tested with plain dicts.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from aadesh_sim.world import CONTAINERS, LOCATIONS

#: Aadesh location -> THOR receptacle types that count as that location (priority order).
LOCATION_TYPES: Dict[str, List[str]] = {
    "kitchen_counter": ["CounterTop"],
    "sink": ["SinkBasin", "Sink"],
    "stove": ["StoveBurner"],
    "fridge": ["Fridge"],
    "dining_table": ["DiningTable"],
    "sofa": ["Sofa"],
    "shelf": ["Shelf", "ShelvingUnit"],
    "bin": ["GarbageCan"],
}

#: Aadesh container -> THOR type. One instance of each is used (see build_world_map).
CONTAINER_TYPES: Dict[str, str] = {"fridge": "Fridge", "drawer": "Drawer", "cabinet": "Cabinet"}

#: THOR object type -> Aadesh catalog names, in the order duplicates are named.
#: A type later in the list only fills a name nothing earlier took (ButterKnife
#: becomes "knife" only if the room has no Knife).
OBJECT_TYPES: List[Tuple[str, List[str]]] = [
    ("Apple", ["apple"]), ("Bread", ["bread"]), ("Egg", ["eggs"]), ("Tomato", ["tomato"]),
    ("Mug", ["coffee_mug"]), ("Cup", ["red_cup", "blue_cup"]), ("Plate", ["plate"]), ("Bowl", ["bowl"]),
    ("Spoon", ["spoon"]), ("Fork", ["fork"]), ("Ladle", ["ladle"]),
    ("Knife", ["knife"]), ("ButterKnife", ["knife"]),
    ("Pan", ["frying_pan"]), ("Kettle", ["kettle"]), ("Pot", ["chai_pot"]),
    ("Bottle", ["water_bottle"]), ("WineBottle", ["beer_bottle"]), ("SoapBottle", ["dish_soap"]),
    ("DishSponge", ["sponge"]), ("Cloth", ["cloth"]), ("PaperTowelRoll", ["paper_towel"]),
    ("SprayBottle", ["floor_cleaner"]),
    ("RemoteControl", ["remote"]), ("CellPhone", ["phone"]), ("Book", ["book"]),
    ("Newspaper", ["newspaper"]), ("Pillow", ["pillow"]), ("KeyChain", ["keys"]),
]

#: Most objects a training scene ever had (train.jsonl: 2-6); THOR scenes stay inside that.
MAX_SCENE_OBJECTS = 6

Point = Tuple[float, float]  # (x, z) on the floor


# ---------------------------------------------------------------- geometry helpers

def _box(o: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float]]:
    bb = o.get("axisAlignedBoundingBox") or {}
    c = bb.get("center") or o["position"]
    s = bb.get("size") or {"x": 0.1, "y": 0.1, "z": 0.1}
    return c, s


def footprint_area(o: Dict[str, Any]) -> float:
    _, s = _box(o)
    return float(s["x"]) * float(s["z"])


def closest_footprint_point(o: Dict[str, Any], p: Point) -> Point:
    """Closest point to ``p`` on the object's axis-aligned floor footprint."""
    c, s = _box(o)
    hx, hz = s["x"] / 2, s["z"] / 2
    return (min(max(p[0], c["x"] - hx), c["x"] + hx), min(max(p[1], c["z"] - hz), c["z"] + hz))


def footprint_distance(o: Dict[str, Any], p: Point) -> float:
    q = closest_footprint_point(o, p)
    return math.hypot(q[0] - p[0], q[1] - p[1])


def object_distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    cb, _ = _box(b)
    return footprint_distance(a, (cb["x"], cb["z"]))


# ---------------------------------------------------------------- the map

@dataclass
class WorldMap:
    anchors: Dict[str, str] = field(default_factory=dict)        # location -> receptacle id the robot goes to
    members: Dict[str, List[str]] = field(default_factory=dict)  # location -> every receptacle id that counts
    containers: Dict[str, str] = field(default_factory=dict)     # container -> THOR id
    objects: Dict[str, str] = field(default_factory=dict)        # catalog name -> THOR id
    notes: List[str] = field(default_factory=list)
    shelf_is_cabinet: bool = False

    @property
    def locations(self) -> List[str]:
        return [l for l in LOCATIONS if l in self.anchors]

    def name_of(self, oid: str) -> Optional[str]:
        for name, i in self.objects.items():
            if i == oid:
                return name
        return None

    def to_json(self) -> Dict[str, Any]:
        return {"anchors": self.anchors, "containers": self.containers, "objects": self.objects,
                "locations": self.locations, "shelf_is_cabinet": self.shelf_is_cabinet, "notes": self.notes}


def _by_type(objs: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for o in objs:
        out.setdefault(o["objectType"], []).append(o)
    for v in out.values():
        v.sort(key=lambda o: o["objectId"])
    return out


def _reachable_near(o: Dict[str, Any], reachable: Optional[Sequence[Point]], max_d: float = 1.0) -> bool:
    if not reachable:
        return True
    return any(footprint_distance(o, p) <= max_d for p in reachable)


def build_world_map(objs: Sequence[Dict[str, Any]], reachable: Optional[Sequence[Point]] = None) -> WorldMap:
    """Pick which THOR objects play which Aadesh roles in this room."""
    wm = WorldMap()
    types = _by_type(objs)
    by_id = {o["objectId"]: o for o in objs}

    # Locations: the largest reachable receptacle of the first type present is the anchor;
    # every receptacle of the listed types counts as being "at" that location.
    for loc, tnames in LOCATION_TYPES.items():
        cands = [o for t in tnames for o in types.get(t, [])]
        if not cands:
            continue
        # The anchor is where things get put: it must be a THOR receptacle (a Sink is
        # not, its SinkBasin is). Every listed type still counts for "where is X".
        ok = [o for o in cands if o.get("receptacle", True) and _reachable_near(o, reachable)]
        if not ok:
            wm.notes.append(f"{loc}: {len(cands)} found, none reachable")
            continue
        if loc == "stove":
            anchor = ok[0]
        else:
            first_type = next(t for t in tnames if any(o["objectType"] == t for o in ok))
            anchor = max((o for o in ok if o["objectType"] == first_type), key=footprint_area)
        wm.anchors[loc] = anchor["objectId"]
        wm.members[loc] = [o["objectId"] for o in cands]

    if "fridge" in wm.anchors:
        wm.containers["fridge"] = wm.anchors["fridge"]

    def pick_container(tname: str, near_loc: Optional[str]) -> Optional[Dict[str, Any]]:
        cands = [o for o in types.get(tname, []) if o.get("openable", True) and _reachable_near(o, reachable)]
        if not cands:
            return None
        ref = by_id.get(wm.anchors.get(near_loc, "")) if near_loc else None

        def key(o):
            c, sz = _box(o)
            low = 0 if 0.25 <= c["y"] <= 1.15 else 1  # waist-height first: easy to see into from standing
            volume = round(sz["x"] * sz["y"] * sz["z"], 3)  # then the roomiest: small drawers refuse items
            return (low, -volume, object_distance(o, ref) if ref else 0.0, o["objectId"])
        return min(cands, key=key)

    drawer = pick_container("Drawer", "kitchen_counter")
    if drawer:
        wm.containers["drawer"] = drawer["objectId"]
    cabinet = pick_container("Cabinet", "shelf" if "shelf" in wm.anchors else "kitchen_counter")
    if cabinet:
        wm.containers["cabinet"] = cabinet["objectId"]
        if "shelf" not in wm.anchors:
            # Aadesh puts the cabinet "at the shelf"; with no shelf in the room the cabinet stands in for it.
            wm.anchors["shelf"] = cabinet["objectId"]
            wm.members["shelf"] = []
            wm.shelf_is_cabinet = True
            wm.notes.append("no shelf in this room: the cabinet stands in for the shelf location")
    if "drawer" in wm.containers and "kitchen_counter" not in wm.anchors:
        wm.notes.append("drawer found but no counter: drawer unusable")
        del wm.containers["drawer"]

    # Objects: name each instance whose location resolves first; then, for names still
    # free, instances lying somewhere Aadesh has no name for (floor, side table) but not
    # shut away in a closed drawer/cabinet. Those can't appear in a scene until episode
    # setup moves them to a named location.
    def hidden(o):
        for pid in o.get("parentReceptacles") or []:
            p = by_id.get(pid)
            if p and p.get("openable") and not p.get("isOpen"):
                return True
        return False

    for strict in (True, False):
        for tname, names in OBJECT_TYPES:
            for o in types.get(tname, []):
                free = [n for n in names if n not in wm.objects]
                if not free:
                    break
                if not o.get("pickupable", True) or o["objectId"] in wm.objects.values():
                    continue
                if strict and resolve_location(o, by_id, wm) is None:
                    continue
                if not strict and hidden(o):
                    continue
                wm.objects[free[0]] = o["objectId"]
    return wm


def resolve_location(o: Dict[str, Any], by_id: Dict[str, Dict[str, Any]], wm: WorldMap,
                     depth: int = 0) -> Optional[str]:
    """Aadesh location (or container name) of a THOR object, or None if it is somewhere
    Aadesh has no name for (the floor, a side table, a drawer that isn't *the* drawer)."""
    if depth > 4:
        return None
    pids = o.get("parentReceptacles") or []
    # THOR lists every receptacle under an object: a pan on a burner is "on" the burner
    # and on the counter the burner sits in. Take the most specific named place.
    direct = []
    for pid in pids:
        direct += [c for c, cid in wm.containers.items() if pid == cid]
        direct += [loc for loc, ids in wm.members.items() if pid in ids]
    if direct:
        specific = [d for d in direct if d != "kitchen_counter"]
        return (specific or direct)[0]
    for pid in pids:
        parent = by_id.get(pid)
        if parent is None or parent["objectType"] in CONTAINER_TYPES.values():
            continue  # inside an unmapped drawer/cabinet: hidden from Aadesh
        found = resolve_location(parent, by_id, wm, depth + 1)
        if found:
            return found
    return None


def thor_locations(objs: Sequence[Dict[str, Any]], wm: WorldMap, held: Optional[str] = None,
                   handed: Optional[Dict[str, str]] = None) -> Dict[str, Optional[str]]:
    """Where THOR says each mapped object is, in Aadesh terms (for the sync check)."""
    by_id = {o["objectId"]: o for o in objs}
    handed = handed or {}
    out: Dict[str, Optional[str]] = {}
    for name, oid in wm.objects.items():
        if oid in handed:
            out[name] = f"person:{handed[oid]}"
        elif oid == held:
            out[name] = "robot"
        elif oid in by_id:
            out[name] = resolve_location(by_id[oid], by_id, wm)
        else:
            out[name] = None
    return out


def requirements_problems(wm: WorldMap, objects: Sequence[str], locations: Sequence[str]) -> List[str]:
    problems = [f"no {n} in this room" for n in objects if n not in wm.objects]
    problems += [f"no {l} in this room" for l in locations if l not in wm.anchors]
    return problems


def scene_from_thor(objs: Sequence[Dict[str, Any]], wm: WorldMap, robot_location: str,
                    held: Optional[str] = None, required: Sequence[str] = (),
                    people: Optional[Dict[str, Dict[str, Any]]] = None, stove_on: bool = False,
                    hot: Sequence[str] = (), battery: int = 90, exclude: Sequence[str] = (),
                    max_objects: int = MAX_SCENE_OBJECTS, seed: int = 0) -> Dict[str, Any]:
    """The Aadesh scene dict for the current THOR state.

    ``required`` objects are always listed; the rest of the slots (up to
    ``max_objects``) are filled with other mapped objects, chosen with ``seed``.
    People, the stove flag, ``hot`` and the battery come from the episode: THOR
    has no people and no notion of hot liquid.
    """
    by_id = {o["objectId"]: o for o in objs}
    locs = thor_locations(objs, wm, held=held)
    chosen = [n for n in required if n in wm.objects and locs.get(n)]
    others = sorted(n for n, l in locs.items() if l and n not in chosen and n not in set(exclude))
    random.Random(seed).shuffle(others)
    chosen += others[: max(0, max_objects - len(chosen))]

    objects: Dict[str, Any] = {}
    for n in chosen:
        info: Dict[str, Any] = {"location": locs[n]}
        if n in hot:
            info["hot"] = True
        objects[n] = info
    containers = {}
    for c in CONTAINERS:
        cid = wm.containers.get(c)
        containers[c] = {"open": bool(by_id[cid].get("isOpen")) if cid in by_id else False}
    held_name = wm.name_of(held) if held else None
    return {
        "robot": {"location": robot_location, "holding": held_name if held_name in objects else None,
                  "battery": battery},
        "stove_on": bool(stove_on),
        "containers": containers,
        "objects": objects,
        "people": {k: {"location": v["location"], "child": bool(v.get("child", False))}
                   for k, v in (people or {}).items()},
    }
