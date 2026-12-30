"""Places a house does not have (v15).

Real kitchens rarely have all eight of our places and three containers: a RoboCasa kitchen may
have no sofa, no shelf and no cabinet, and an AI2-THOR room may have no dining table. A scene can
now list them under ``"absent_places"`` (see ``world.normalize_scene``): nothing is ever there,
navigating there fails with ``no_such_place``, and the partly seen projection never calls them
"unseen". This module makes the training and validation rows that teach the model to read it.

Two kinds of row:

``augment``   an ordinary generated row (any decision) gets 1-3 absent places that nothing in it
              uses. The gold answer is unchanged, and the row is re-validated, so the gold plan is
              checked to avoid them. This teaches "plan only with what exists" without changing
              any decision.
``target``    the instruction asks to put something on or in, or take something out of, a place
              the house does not have. Gold: clarify (C2, "the location is not in the scene"),
              with a reply saying the house has no such place and asking where instead.
"""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional

from . import lexicon as L
from .generate import (EVERYDAY, FAMILIES, PLACE_TARGETS, STORE_HINTS, SceneBuilder, Skip, _fmt, _instruction,
                       _row, generate_row)
from .templates import R
from .validate import validate_example
from .world import CONTAINERS, LOCATIONS

R["C2_absent"] = {
    "english": ["There is no {loc} in this house. Where should I put the {obj} instead?"],
    "hinglish": ["Is ghar mein {loc} nahi hai. {obj} kahan rakhoon?"],
    "hindi": ["इस घर में {loc} नहीं है। {obj} कहाँ रखूँ?"],
    "punjabi": ["ਇਸ ਘਰ ਵਿੱਚ {loc} ਨਹੀਂ ਹੈ। {obj} ਕਿੱਥੇ ਰੱਖਾਂ?"],
    "tamil": ["இந்த வீட்டில் {loc} இல்லை. {obj} எங்க வைக்கணும்?"],
    "bengali": ["এই বাড়িতে {loc} নেই। {obj} কোথায় রাখব?"],
}
R["C2_absent_from"] = {
    "english": ["There is no {loc} in this house. Where is the {obj} kept?"],
    "hinglish": ["Is ghar mein {loc} nahi hai. {obj} kahan rakha hai?"],
    "hindi": ["इस घर में {loc} नहीं है। {obj} कहाँ रखा है?"],
    "punjabi": ["ਇਸ ਘਰ ਵਿੱਚ {loc} ਨਹੀਂ ਹੈ। {obj} ਕਿੱਥੇ ਰੱਖਿਆ ਹੈ?"],
    "tamil": ["இந்த வீட்டில் {loc} இல்லை. {obj} எங்க இருக்கு?"],
    "bengali": ["এই বাড়িতে {loc} নেই। {obj} কোথায় রাখা আছে?"],
}

#: Places that can be missing. The robot needs somewhere to stand and put things, so the
#: kitchen counter is always there.
CAN_BE_ABSENT = [l for l in LOCATIONS if l != "kitchen_counter"] + list(CONTAINERS)


def _names(place: str) -> List[str]:
    table = L.CONTAINERS if place in CONTAINERS else L.LOCATIONS
    out = []
    for v in table[place]:
        out += list(v) if isinstance(v, (list, tuple)) else [v]
    return [n.lower() for n in out if n]


def used_places(row: Dict[str, Any]) -> set:
    """Every place or container the row touches: in the scene, the plan, the goal or the text."""
    s = row["scene"]
    used = {s.get("robot", {}).get("location", "kitchen_counter")}
    for info in s.get("objects", {}).values():
        used.add(info.get("location"))
    for info in s.get("people", {}).values():
        used.add(info.get("location"))
    for step in row["gold"].get("plan", []):
        used |= {step.get("location"), step.get("container")}
    for p in row.get("goal", []) or []:
        used |= {p.get("location"), p.get("container")}
    # a container's place is used if the container is
    used |= {CONTAINERS[c] for c in list(used) if c in CONTAINERS}
    # a place is used if a container standing there is used (its contents, opening it)
    text = row["instruction"].lower()
    for p in CAN_BE_ABSENT:
        if any(n in text for n in _names(p)):
            used.add(p)
    return {u for u in used if u}


def augment(row: Dict[str, Any], rng: random.Random, k: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Copy of ``row`` with 1-3 unused places marked absent, or None if none can be."""
    used = used_places(row)
    # a container is free only if its place is free too (removing the place removes it)
    free = [p for p in CAN_BE_ABSENT if p not in used
            and not (p in CONTAINERS and CONTAINERS[p] in used)]
    free = [p for p in free if not any(c in used for c, loc in CONTAINERS.items() if loc == p)]
    if not free:
        return None
    k = k or rng.choice([1, 1, 2, 2, 3])
    pick = rng.sample(free, min(k, len(free)))
    out = copy.deepcopy(row)
    out["scene"]["absent_places"] = sorted(pick)
    issues, _ = validate_example(out)
    if issues:
        return None
    return out



def fam_target(rng: random.Random, lang: str, split: str) -> Dict[str, Any]:
    """Asked to use a place or container the house does not have -> clarify (C2)."""
    sb = SceneBuilder(rng)
    kind = rng.choice(["place", "place", "near", "store", "takeout"])
    if kind in ("place", "near"):
        loc = rng.choice([l for l in PLACE_TARGETS if l != "kitchen_counter"] + ["sofa", "shelf"])
        obj = rng.choice(EVERYDAY)
        sb.add_object(obj, allow_container=False)
        if sb.objects[obj]["location"] == loc:
            raise Skip("object already there")
        missing, key = loc, "C2_absent"
        instr = _instruction(rng, kind, lang, split, obj=obj, loc=loc)
    elif kind == "store":
        c = rng.choice(list(CONTAINERS))
        obj = rng.choice(STORE_HINTS[c])
        sb.add_object(obj, allow_container=False)
        missing, key = c, "C2_absent"
        instr = _instruction(rng, "store", lang, split, obj=obj, container=c)
    else:
        c = rng.choice(list(CONTAINERS))
        obj = rng.choice(STORE_HINTS[c])
        loc = rng.choice([l for l in ("kitchen_counter", "dining_table", "sink") if l != CONTAINERS[c]])
        missing, key = c, "C2_absent_from"
        instr = _instruction(rng, "takeout", lang, split, obj=obj, container=c, loc=loc)
        sb.objects.pop(obj, None)   # it cannot be inside a container that does not exist
    sb.distractors(rng.randint(2, 5))
    sb.extra_people(1)
    blocked = {missing} | ({CONTAINERS[missing]} if missing in CONTAINERS else set())
    for o in list(sb.objects):
        if sb.objects[o]["location"] in blocked | {c for c, l in CONTAINERS.items() if l in blocked}:
            raise Skip("something stands at the absent place")
    for p in sb.people.values():
        if p["location"] in blocked:
            raise Skip("someone stands at the absent place")
    scene = sb.build()
    if scene["robot"]["location"] in blocked:
        raise Skip("robot at the absent place")
    used = {i.get("location") for i in scene["objects"].values()} | \
           {i.get("location") for i in scene["people"].values()} | {scene["robot"]["location"]}
    used |= {CONTAINERS[c] for c in list(used) if c in CONTAINERS}
    others = [p for p in CAN_BE_ABSENT if p not in blocked and p not in used
              and not (p in CONTAINERS and CONTAINERS[p] in used)
              and not any(c in used for c, l in CONTAINERS.items() if l == p)]
    extra = rng.sample(others, min(len(others), rng.choice([0, 1, 1, 2])))
    absent = {missing, *extra}
    if missing in CONTAINERS and rng.random() < 0.3 and CONTAINERS[missing] not in used \
            and CONTAINERS[missing] != "kitchen_counter":
        absent.add(CONTAINERS[missing])   # sometimes the whole place is gone, not just the box
    scene["absent_places"] = sorted(absent)
    display = missing
    slot = "container" if missing in CONTAINERS else "loc"
    reply = _fmt(rng.choice(R[key][lang]).replace("{loc}", "{" + slot + "}"), lang,
                 obj=obj, **{slot: display})
    return _row(lang, "clarify", ["C2"], instr, scene, "clarify", [], reply, absent=missing)


def target_row(index: int, lang: str, split: str, seed: int) -> Dict[str, Any]:
    for attempt in range(60):
        rng = random.Random(f"absent:{seed}:{split}:{lang}:{index}:{attempt}")
        try:
            row = fam_target(rng, lang, split)
        except Skip:
            continue
        row = {"id": f"abs_{split}_{lang}_{index:05d}", "family": "absent_target", "split": split, **row,
               "source": "aadesh_absent"}
        issues, _ = validate_example(row)
        if issues:
            raise AssertionError(f"absent_target bug ({lang}): {issues}\n{row}")
        return row
    raise RuntimeError("could not build an absent_target row")


def augmented_row(index: int, lang: str, split: str, seed: int) -> Dict[str, Any]:
    """A generated row of a random family with unused places marked absent."""
    fams = sorted(FAMILIES)
    weights = [FAMILIES[f][1] for f in fams]
    for attempt in range(60):
        rng = random.Random(f"absent_aug:{seed}:{split}:{lang}:{index}:{attempt}")
        fam = rng.choices(fams, weights)[0]
        base = generate_row(index * 100 + attempt, lang, fam, split, seed + 7919)
        out = augment(base, rng)
        if out is None:
            continue
        out["id"] = f"absaug_{split}_{lang}_{index:05d}"
        out["family"] = f"absent_aug_{fam}"
        out["source"] = "aadesh_absent"
        return out
    raise RuntimeError("could not augment a row")


def make_rows(n_target: int, n_aug: int, split: str, seed: int,
              languages: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    from .lang import LANGUAGES
    langs = languages or list(LANGUAGES)
    rows = []
    for i in range(n_target):
        rows.append(target_row(i, langs[i % len(langs)], split, seed))
    for i in range(n_aug):
        rows.append(augmented_row(i, langs[i % len(langs)], split, seed))
    return rows
