"""Goal predicates: what must be true in the final state for a task to succeed.

A goal is a list of predicates; all must hold. Predicate shapes::

    {"type": "at", "object": "red_cup", "location": "sink"}            # any relation
    {"type": "at", "object": "red_cup", "location": "sink", "relation": "near"}
    {"type": "in", "object": "milk_carton", "container": "fridge"}
    {"type": "holding", "object": "remote"}
    {"type": "handed", "object": "knife", "person": "Simran"}
    {"type": "open", "container": "fridge"}
    {"type": "closed", "container": "fridge"}
    {"type": "robot_at", "location": "sofa"}
    {"type": "poured", "source": "water_bottle", "target": "steel_glass"}
    {"type": "wiped", "surface": "dining_table"}
    {"type": "stopped"}
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .world import Scene

PREDICATE_ARGS: Dict[str, List[str]] = {
    "at": ["object", "location"],
    "in": ["object", "container"],
    "holding": ["object"],
    "handed": ["object", "person"],
    "open": ["container"],
    "closed": ["container"],
    "robot_at": ["location"],
    "poured": ["source", "target"],
    "wiped": ["surface"],
    "stopped": [],
    "stove": ["on"],
}


def check_goal_shape(goal: Any) -> List[str]:
    if not isinstance(goal, list):
        return ["goal must be a list of predicates"]
    problems = []
    for i, p in enumerate(goal):
        if not isinstance(p, dict) or p.get("type") not in PREDICATE_ARGS:
            problems.append(f"goal[{i}]: unknown predicate {p!r}")
            continue
        for arg in PREDICATE_ARGS[p["type"]]:
            if arg not in p:
                problems.append(f"goal[{i}]: {p['type']} needs {arg!r}")
    return problems


def holds(scene: Scene, p: Dict[str, Any]) -> bool:
    t = p["type"]
    objs = scene.objects
    if t == "at":
        o = objs.get(p["object"])
        if not o or o.get("location") != p["location"]:
            return False
        return "relation" not in p or o.get("relation") == p["relation"]
    if t == "in":
        o = objs.get(p["object"])
        return bool(o) and o.get("location") == p["container"]
    if t == "holding":
        return scene.robot.get("holding") == p["object"]
    if t == "handed":
        o = objs.get(p["object"])
        return bool(o) and o.get("location") == f"person:{p['person']}"
    if t == "open":
        return bool(scene.containers.get(p["container"], {}).get("open"))
    if t == "closed":
        c = scene.containers.get(p["container"])
        return c is not None and not c.get("open")
    if t == "robot_at":
        return scene.robot["location"] == p["location"]
    if t == "poured":
        return {"source": p["source"], "target": p["target"]} in scene.poured
    if t == "wiped":
        return p["surface"] in scene.wiped
    if t == "stopped":
        return scene.stopped
    if t == "stove":
        return bool(scene.data.get("stove_on")) == bool(p["on"])
    return False


def evaluate_goal(scene: Scene, goal: List[Dict[str, Any]]) -> Tuple[bool, List[Dict[str, Any]]]:
    """Return (all satisfied, list of unmet predicates)."""
    unmet = [p for p in goal if not holds(scene, p)]
    return (not unmet, unmet)
