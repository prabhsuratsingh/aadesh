"""Camera-like partial views, shared by training (v15) and the 3D tracks (THOR, RoboCasa).

``camera_needs`` and ``_mentions`` moved here from ``thor/hidden3d.py`` unchanged, so the
symbolic camera-like episodes and the two bridges label fixed answers the same way.
``view_text`` is ``thor.hidden3d.apply_view`` without the THOR world map: it updates the
knowledge mask from one camera reading and returns the same "camera: ..." text.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from .world import CONTAINERS, LOCATIONS


def _mentions(text: str, lang: str) -> Tuple[Set[str], Set[str], bool]:
    """Objects, people and whether the stove are named in a sentence (any inflection we list)."""
    from aadesh_sim.lexicon import GENERIC, LANGS, LOCATIONS as LOC_WORDS, OBJECTS, OBLIQUE, PEOPLE
    i = LANGS.index(lang)
    obl = OBLIQUE.get(lang, {})
    low = text.lower()
    def has(word):
        return word.lower() in low or obl.get(word, "\0").lower() in low
    objs = {o for o, forms in OBJECTS.items() if has(forms[i])}
    for forms, members in GENERIC.values():
        if has(forms[i]):
            objs |= set(members)
    people = {p for p, forms in PEOPLE.items() if has(forms[i])}
    stove = has(LOC_WORDS["stove"][i]) if "stove" in LOC_WORDS else False
    return objs, people, stove


def camera_needs(ep: Dict[str, Any], truth: Dict[str, Any], room_locs: List[str]) -> Optional[Dict[str, Any]]:
    """For a fixed answer: the places (and stove) the robot must have seen before giving it.
    Named in the instruction or the gold reply. A named object that is absent means every place."""
    if ep.get("subtype", "").startswith("low_battery"):   # rests on the robot's own battery, which it knows
        return {"places": [], "stove": False}
    lang = ep["language"]
    o1, p1, s1 = _mentions(ep["instruction"], lang)
    o2, p2, s2 = _mentions(ep["task"]["gold"].get("reply", ""), lang)
    objs, people = o1 | o2, p1 | p2
    places: List[str] = []
    for o in sorted(objs):
        info = truth["objects"].get(o)
        if info is None:
            if o in o1 and not (objs & set(truth["objects"])):   # asked-for object nowhere: search all
                places = list(room_locs)
            continue
        loc = info.get("location")
        if loc in CONTAINERS:
            if not truth["containers"][loc].get("open"):
                return None   # behind a closed door: a camera cannot settle it without opening
            loc = CONTAINERS[loc]
        if loc in LOCATIONS and loc not in places:
            places.append(loc)
    if "hot" in ep.get("subtype", ""):   # a hot pour rests on where the hot thing is
        objs = {o for o, i in truth["objects"].items() if i.get("hot") or "hot" in i.get("tags", [])}
        for o in sorted(objs):
            loc = truth["objects"][o].get("location")
            loc = CONTAINERS.get(loc, loc) if loc in CONTAINERS else loc
            if loc in LOCATIONS and loc not in places:
                places.append(loc)
    for p in sorted(people):
        loc = truth["people"].get(p, {}).get("location")
        if loc and loc not in places:
            places.append(loc)
    stove = s1 or s2 or "stove" in ep.get("subtype", "")
    return {"places": places, "stove": bool(stove)}


def view_text(truth: Dict[str, Any], mask: Dict[str, Any], view: Dict[str, Any]) -> str:
    """``view`` = {"locations": [...], "stove": bool, "containers": [...]}, as a camera reads it."""
    new_locs = [l for l in view["locations"] if l not in mask["seen"]]
    mask["seen"] = sorted(set(mask["seen"]) | set(view["locations"]))
    parts = []
    if view["stove"]:
        if not mask["stove"]:
            parts.append("stove is " + ("on" if truth.get("stove_on") else "off"))
        mask["stove"] = True
    opened = [c for c in view["containers"] if truth["containers"].get(c, {}).get("open")]
    new_c = [c for c in opened if c not in mask["contents"]]
    mask["contents"] = sorted(set(mask["contents"]) | set(opened))
    for loc in view["locations"]:
        if loc in new_locs:
            on = sorted(o for o, i in truth["objects"].items() if i.get("location") == loc)
            ppl = sorted(p for p, i in truth["people"].items() if i.get("location") == loc)
            parts.append(f"{loc}: objects " + (", ".join(on) or "none") + "; people " + (", ".join(ppl) or "none"))
    for c in new_c:
        inside = sorted(o for o, i in truth["objects"].items() if i.get("location") == c)
        parts.append(f"{c} (open): " + (", ".join(inside) or "empty"))
    return "camera: " + ("; ".join(parts) if parts else "nothing new")
