"""From a pixel to an Aadesh place: depth, camera pose, and the robot's map of furniture.

The per-view perception model says *what* it sees and *where in the picture* (a point).
Which named place the object is on is then a geometry question, not a recognition one:

1. back-project the point with the depth image and the camera pose to a 3D point;
2. find the mapped receptacle it rests on (or is inside), using the room's furniture map,
   which the robot knows the same way it knows where "the sink" is;
3. name that receptacle's Aadesh place.

AI2-THOR conventions (Unity, left-handed): x right, y up, z forward; yaw turns clockwise
seen from above (forward = (sin yaw, 0, cos yaw)); camera horizon > 0 looks down;
``fieldOfView`` is the vertical field of view; the depth frame is metric depth along the
camera's forward axis.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

Vec = Tuple[float, float, float]


def camera_from_metadata(md: Dict[str, Any], width: int, height: int) -> Dict[str, Any]:
    cam = md.get("cameraPosition") or md["agent"]["position"]
    return {"pos": [cam["x"], cam["y"], cam["z"]], "yaw": md["agent"]["rotation"]["y"],
            "horizon": md["agent"].get("cameraHorizon", 0.0), "fov": md.get("fov", 90.0),
            "width": width, "height": height}


def _axes(yaw: float, horizon: float) -> Tuple[Vec, Vec, Vec]:
    y, p = math.radians(yaw), math.radians(horizon)
    forward = (math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p))
    up = (math.sin(y) * math.sin(p), math.cos(p), math.cos(y) * math.sin(p))
    right = (math.cos(y), 0.0, -math.sin(y))
    return right, up, forward


def backproject(u: float, v: float, depth: float, cam: Dict[str, Any]) -> Vec:
    """Pixel (u, v) in the camera's image (pixels), metric depth -> world point."""
    f = (cam["height"] / 2) / math.tan(math.radians(cam["fov"]) / 2)
    xc = (u - cam["width"] / 2) / f * depth
    yc = -(v - cam["height"] / 2) / f * depth
    r, up, fw = _axes(cam["yaw"], cam["horizon"])
    p = cam["pos"]
    return tuple(p[i] + xc * r[i] + yc * up[i] + depth * fw[i] for i in range(3))  # type: ignore


def project(pt: Sequence[float], cam: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """World point -> (u, v, depth), or None if behind the camera. Inverse of backproject."""
    r, up, fw = _axes(cam["yaw"], cam["horizon"])
    d = [pt[i] - cam["pos"][i] for i in range(3)]
    z = sum(d[i] * fw[i] for i in range(3))
    if z <= 1e-6:
        return None
    f = (cam["height"] / 2) / math.tan(math.radians(cam["fov"]) / 2)
    x = sum(d[i] * r[i] for i in range(3))
    y = sum(d[i] * up[i] for i in range(3))
    return cam["width"] / 2 + x / z * f, cam["height"] / 2 - y / z * f, z


def depth_at(depth, u: float, v: float, r: int = 2) -> Optional[float]:
    """Median valid depth in a small window around (u, v); depth is an HxW array (metres)."""
    h, w = depth.shape[:2]
    iu, iv = int(round(u)), int(round(v))
    vals = [float(depth[j][i]) for j in range(max(0, iv - r), min(h, iv + r + 1))
            for i in range(max(0, iu - r), min(w, iu + r + 1)) if 0.05 < float(depth[j][i]) < 20]
    if not vals:
        return None
    vals.sort()
    return vals[len(vals) // 2]


# ----------------------------------------------------------------- the map ----

def receptacle_map(objs: Sequence[Dict[str, Any]], wm) -> List[Dict[str, Any]]:
    """Every mapped receptacle's box, with the Aadesh place it stands for."""
    by_id = {o["objectId"]: o for o in objs}
    out = []
    seen = set()
    for c, cid in wm.containers.items():
        if cid in by_id:
            out.append(_box(by_id[cid], c, inside=True))
            seen.add(cid)
    for loc, ids in wm.members.items():
        for oid in ids:
            if oid in by_id and oid not in seen:
                out.append(_box(by_id[oid], loc, inside=False))
                seen.add(oid)
    return out


def _box(o: Dict[str, Any], place: str, inside: bool) -> Dict[str, Any]:
    bb = o.get("axisAlignedBoundingBox") or {}
    c, s = bb.get("center") or o["position"], bb.get("size") or {"x": 0.3, "y": 0.3, "z": 0.3}
    return {"place": place, "id": o["objectId"], "inside": inside,
            "center": [c["x"], c["y"], c["z"]], "size": [s["x"], s["y"], s["z"]]}


GEO_RULES = ("v1", "highest", "tie05", "tie10", "tie15", "tie20")


def default_rule() -> str:
    return os.environ.get("AADESH_GEO_RULE", "tie10")


def assign_place(pt: Sequence[float], recs: List[Dict[str, Any]], margin: float = 0.06,
                 above: float = 0.40, below: float = 0.10, rule: Optional[str] = None) -> Optional[str]:
    """The place a world point rests on (or is inside).

    1. A shallow receptacle whose box contains the point (a sink basin, a shelf board):
       the smallest such.
    2. Otherwise the surface directly beneath the point: among receptacles whose footprint
       contains it and whose top is at most ``below`` above it and at most ``above`` below
       it. Rule "tieNN" (default tie10): the highest top, but every surface whose top is
       within NN cm of it counts as tied and the smallest footprint among those wins (a sink
       basin or stove top sits a few cm below the counter around it). "highest" is the
       strict highest top (sink -> counter 600 times on the dataset); "v1" is the smallest
       footprint (shelf under a dining table won: 65 misplacements in the iTHOR track).
    3. Only then a container whose box contains the point (fridge, cabinet, drawer). A sink
       is set into a cabinet's box, so containers must not win over surfaces.
    """
    x, y, z = pt
    shallow, surfaces, inside = [], [], []
    for r in recs:
        (cx, cy, cz), (sx, sy, sz) = r["center"], r["size"]
        if not (abs(x - cx) <= sx / 2 + margin and abs(z - cz) <= sz / 2 + margin):
            continue
        top, bottom = cy + sy / 2, cy - sy / 2
        if r["inside"]:
            if bottom + 0.02 <= y <= top - 0.02:
                inside.append((sx * sy * sz, r))
            continue
        if bottom <= y <= top and sy < 0.5:
            shallow.append((sx * sz, r))
        elif -below <= y - top <= above:
            surfaces.append((-top, sx * sz, r))
    if shallow:
        return min(shallow, key=lambda t: t[0])[1]["place"]
    if surfaces:
        rule = rule or default_rule()
        if rule == "v1":
            return min(surfaces, key=lambda t: t[1])[2]["place"]
        if rule == "highest":
            return min(surfaces, key=lambda t: (t[0], t[1]))[2]["place"]
        tol = int(rule[3:]) / 100.0
        best = min(t[0] for t in surfaces)
        tied = [t for t in surfaces if t[0] <= best + tol]
        return min(tied, key=lambda t: t[1])[2]["place"]
    if inside:
        return min(inside, key=lambda t: t[0])[1]["place"]
    return None


def nearest_place(pt: Sequence[float], recs: List[Dict[str, Any]], max_dist: float = 0.6) -> Optional[str]:
    """Fallback: the receptacle whose box is closest in the floor plane."""
    best, bd = None, max_dist
    for r in recs:
        (cx, _, cz), (sx, _, sz) = r["center"], r["size"]
        dx = max(0.0, abs(pt[0] - cx) - sx / 2)
        dz = max(0.0, abs(pt[2] - cz) - sz / 2)
        d = math.hypot(dx, dz)
        if d < bd:
            best, bd = r["place"], d
    return best


def place_of_pixel(u: float, v: float, depth, cam: Dict[str, Any], recs: List[Dict[str, Any]],
                   rule: Optional[str] = None) -> Optional[str]:
    d = depth_at(depth, u, v)
    if d is None:
        return None
    pt = backproject(u, v, d, cam)
    return assign_place(pt, recs, rule=rule) or nearest_place(pt, recs)


def mask_point(mask) -> Optional[Tuple[float, float, int]]:
    """(u, v, pixel count) of a boolean mask's pixel nearest its centroid, so the point is on the object."""
    import numpy as np
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    cx, cy = xs.mean(), ys.mean()
    k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    return float(xs[k]), float(ys[k]), int(len(xs))
