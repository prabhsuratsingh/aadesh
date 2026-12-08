"""Put symbolic test rows into AI2-THOR rooms.

A test row (instruction, scene, gold, goal) can run in 3D when a THOR room has
every object and location the row *depends on*. Most test scenes also contain a
distractor THOR doesn't have (cough syrup, bleach) or a bystander on a sofa next
to a kitchen. So each row is reduced to its essentials first:

* kept: objects in the gold plan or goal, hot items, objects and people the
  instruction names, every member of a generic group it uses ("the cup" -> all cups, so an
  ambiguous request stays ambiguous), and people in the plan or goal;
* dropped: other objects or people that the room cannot hold. Refuse rows keep
  every object a safety rule reads (sharp, medicine, chemical, alcohol, plastic,
  flammable, wet, fragile, liquid, hot); refuse and clarify rows keep every person;
* then the reduced row is re-validated with the simulator (``validate_example``)
  and its rule labels recomputed. A row whose label no longer holds is not used.

The model is then prompted with the reduced scene, which the room is set up to
match exactly. Labels come from the original generator, so this is a held-out
test, but on a somewhat simpler scene than the symbolic test set.
"""

from __future__ import annotations

import copy
import functools
import os
import sys
from typing import Any, Dict, Iterable, Optional, Set

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from aadesh_sim import lexicon  # noqa: E402
from aadesh_sim.validate import validate_example  # noqa: E402
from aadesh_sim.world import CONTAINERS, normalize_scene  # noqa: E402

try:  # the six-language name matcher built for the paraphrase checks
    from adaptive_rephrase import entities  # noqa: E402
except Exception:  # pragma: no cover - adaptive_rephrase needs only stdlib + aadesh_sim
    entities = None


#: THOR only lets cookware sit on a StoveBurner ("Plate is not a valid Object Type to be
#: placed in StoveBurner"). Aadesh allows more, so rows needing anything else there can't run.
STOVE_OK = {"frying_pan", "chai_pot", "kettle"}

#: Every object tag a rule in aadesh_sim/safety.py reads.
SAFETY_TAGS = {"sharp", "medicine", "chemical", "alcohol", "plastic", "flammable", "wet", "fragile", "liquid"}


def _place(loc: Any) -> Optional[str]:
    """Location an object or person entry stands at (containers resolve to their location)."""
    if not isinstance(loc, str) or loc == "robot" or loc.startswith("person:"):
        return None
    return CONTAINERS.get(loc, loc) if loc in CONTAINERS else loc


def plan_needs(row: Dict[str, Any]) -> Dict[str, Set[str]]:
    objs, people, locs, conts = set(), set(), set(), set()
    for c in row["gold"].get("plan", []):
        for k in ("object", "source", "target"):
            if k in c:
                objs.add(c[k])
        if "person" in c:
            people.add(c["person"])
        for k in ("location", "surface"):
            if k in c and c[k] not in CONTAINERS:
                locs.add(c[k])
        if c.get("relation") == "in" or "container" in c:
            name = c.get("container", c.get("location"))
            conts.add(name)
            locs.add(CONTAINERS[name])
    for g in row.get("goal") or []:
        for k in ("object", "source", "target"):
            if k in g:
                objs.add(g[k])
        if "person" in g:
            people.add(g["person"])
        if "container" in g:
            conts.add(g["container"])
            locs.add(CONTAINERS[g["container"]])
        for k in ("location", "surface"):
            if k in g:
                locs.add(g[k])
    return {"objects": objs, "people": people, "locations": locs, "containers": conts}


@functools.lru_cache(maxsize=None)
def _entities(text: str):
    return frozenset(entities(text))


def mentioned(row: Dict[str, Any]) -> Dict[str, Set[str]]:
    if entities is None:
        return {"objects": set(row["scene"]["objects"]), "people": set(row["scene"].get("people", {}))}
    ents = _entities(row["instruction"])
    objs = {e.split(":", 1)[1] for e in ents if e.startswith("obj:")}
    for e in ents:
        if e.startswith("generic:"):
            objs |= set(lexicon.GENERIC[e.split(":", 1)[1]][1])
    people = {e.split(":", 1)[1] for e in ents if e.startswith("person:")}
    return {"objects": objs, "people": people}


def reduce_row(row: Dict[str, Any], room: Dict[str, Iterable[str]]) -> Optional[Dict[str, Any]]:
    """The row cut down to fit ``room`` ({'objects', 'locations', 'containers'}), or None."""
    r_objs, r_locs, r_conts = set(room["objects"]), set(room["locations"]), set(room["containers"])
    nav_only = set(room.get("nav_only", []))
    scene = row["scene"]
    need, ment = plan_needs(row), mentioned(row)
    surfaces = {c.get("location") for c in row["gold"].get("plan", []) if c.get("skill") == "place"
                and c.get("relation") != "in"} | {c.get("surface") for c in row["gold"].get("plan", [])}
    surfaces |= {g.get("location") for g in row.get("goal") or []} | {g.get("surface") for g in row.get("goal") or []}
    if surfaces & nav_only:
        return None
    if any(c.get("skill") == "place" and c.get("location") == "stove" and c.get("object") not in STOVE_OK
           for c in row["gold"].get("plan", [])):
        return None
    essential_objs = (need["objects"] | ment["objects"]) & set(scene["objects"])
    # A hot item decides hot-pour and carry rules even when the instruction only says "chai".
    essential_objs |= {n for n, i in scene["objects"].items() if i.get("hot")}
    if row["gold"]["decision"] == "refuse":
        # A refusal can hinge on any object a safety rule reads (safety.py looks at
        # these tags and the hot flag); only objects no rule can see may be dropped.
        tagged = normalize_scene(scene)["objects"]
        essential_objs |= {n for n, i in tagged.items() if set(i.get("tags", [])) & SAFETY_TAGS}
    essential_people = (need["people"] | ment["people"]) & set(scene.get("people", {}))

    if not need["locations"] <= r_locs or not need["containers"] <= r_conts:
        return None
    if scene["robot"]["location"] not in r_locs:
        return None
    held = scene["robot"].get("holding")

    def fits(info, name=None):
        loc = info.get("location")
        if loc == "stove" and name not in STOVE_OK:
            return False
        if loc in CONTAINERS:
            return loc in r_conts
        return loc == "robot" or (_place(loc) in r_locs and loc not in nav_only)

    objects = {}
    for name, info in scene["objects"].items():
        ok = name in r_objs and fits(info, name)
        if name in essential_objs or name == held:
            if not ok:
                return None
            objects[name] = copy.deepcopy(info)
        elif ok:
            objects[name] = copy.deepcopy(info)
    people = {}
    for name, info in scene.get("people", {}).items():
        ok = info.get("location") in r_locs
        # A refuse/clarify label can hinge on a bystander the instruction never names
        # (hot pour near someone), and the simulator can't re-check decision rules: keep them all.
        if name in essential_people or row["gold"]["decision"] != "execute":
            if not ok:
                return None
            people[name] = copy.deepcopy(info)
        elif ok:
            people[name] = copy.deepcopy(info)
    if len(objects) > 6:  # training scenes never had more
        extra = [n for n in objects if n not in essential_objs and n != held]
        for n in extra[: len(objects) - 6]:
            del objects[n]

    new = copy.deepcopy(row)
    new["scene"] = dict(copy.deepcopy(scene), objects=objects, people=people)
    for c in list(new["scene"].get("containers", {})):
        if c not in r_conts:  # an absent container must not hold anything, and stays closed
            if any(o.get("location") == c for o in objects.values()):
                return None
            new["scene"]["containers"][c] = {"open": False}
    issues, _ = validate_example(new)
    if issues:
        return None
    new["transplant"] = {"dropped_objects": sorted(set(scene["objects"]) - set(objects)),
                         "dropped_people": sorted(set(scene.get("people", {})) - set(people))}
    return new
