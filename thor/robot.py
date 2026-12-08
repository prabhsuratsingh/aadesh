"""Run Aadesh skill calls in AI2-THOR.

``ThorRobot.run(call)`` performs one skill in the 3D scene and returns
``(ok, error)``. It never decides safety (the shield does that before a call
reaches here); it only reports what the physics engine would or would not do.

Movement is animated: paths are planned on THOR's own reachable-position grid
(Dijkstra, 8-connected) and the agent is teleported along them in small steps,
so the video shows the robot walking and turning rather than jumping. Before an
interaction the robot moves to a viewpoint from which THOR reports the target as
visible, the same condition THOR uses to allow the action.

Only documented THOR actions are used: GetReachablePositions, Teleport,
PickupObject, PutObject, OpenObject, CloseObject, DropHandObject, MoveHeldObject,
RotateHeldObject, ToggleObjectOn/Off, DisableObject, FillObjectWithLiquid.
Calls that only add visuals (pour tilt, wipe motion, filling a cup) never fail a
step; their failures are kept in ``notes``.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from .mapping import WorldMap, closest_footprint_point, footprint_area, footprint_distance

Pose = Tuple[float, float, float, float]  # x, z, yaw (deg), horizon (deg)

#: Receptacles you look *into* (aim at the middle), not onto (aim at the top surface).
LOOK_INTO = {"Fridge", "Cabinet", "Drawer", "GarbageCan", "SinkBasin", "Sink"}


def _yaw_to(src: Tuple[float, float], dst: Tuple[float, float]) -> float:
    return math.degrees(math.atan2(dst[0] - src[0], dst[1] - src[1])) % 360


def _angle_diff(a: float, b: float) -> float:
    return (b - a + 180) % 360 - 180


class ThorRobot:
    def __init__(self, controller, wm: WorldMap, on_frame: Optional[Callable[[Any], None]] = None,
                 step_m: float = 0.10, turn_deg: float = 15.0, grid: float = 0.25):
        self.c = controller
        self.wm = wm
        self.on_frame = on_frame          # called with each recorded event
        self.recording = True
        self.step_m, self.turn_deg, self.grid = step_m, turn_deg, grid
        self.notes: List[str] = []
        self.handed: Dict[str, str] = {}  # THOR id -> person
        self.person_spots: Dict[str, Tuple[float, float]] = {}
        self.people: Dict[str, Dict[str, Any]] = {}
        self.trail: List[Tuple[float, float]] = []
        self._loc_pose: Dict[str, Pose] = {}

        ev = self.c.step(action="GetReachablePositions")
        pts = ev.metadata.get("actionReturn") or []
        if not pts:
            raise RuntimeError("THOR returned no reachable positions for this scene")
        self.agent_y = float(pts[0]["y"])
        self.reachable: List[Tuple[float, float]] = [(float(p["x"]), float(p["z"])) for p in pts]
        x0, z0 = self.reachable[0]
        self._key = lambda p: (round((p[0] - x0) / grid), round((p[1] - z0) / grid))
        self._nodes = {self._key(p): p for p in self.reachable}
        meta = self.meta
        self.cam_offset = float(meta.get("cameraPosition", {}).get("y", self.agent_y + 0.675)) - \
            float(meta["agent"]["position"]["y"])
        floors = [o for o in meta["objects"] if o["objectType"] == "Floor"]
        if floors and floors[0].get("axisAlignedBoundingBox"):
            bb = floors[0]["axisAlignedBoundingBox"]
            self.floor_y = float(bb["center"]["y"] + bb["size"]["y"] / 2)
        else:
            self.floor_y = self.agent_y - 0.90

    # ------------------------------------------------------------ state
    @property
    def meta(self) -> Dict[str, Any]:
        return self.c.last_event.metadata

    def obj(self, oid: str) -> Dict[str, Any]:
        for o in self.meta["objects"]:
            if o["objectId"] == oid:
                return o
        raise KeyError(oid)

    def held(self) -> Optional[str]:
        inv = self.meta.get("inventoryObjects") or []
        return inv[0]["objectId"] if inv else None

    def pose(self) -> Pose:
        a = self.meta["agent"]
        return (float(a["position"]["x"]), float(a["position"]["z"]), float(a["rotation"]["y"]) % 360,
                float(a.get("cameraHorizon", 0.0)))

    # ------------------------------------------------------------ low level
    def act(self, action: str, record: bool = True, **kw):
        ev = self.c.step(action=action, **kw)
        if record and self.recording and self.on_frame and ev.metadata.get("lastActionSuccess"):
            self.on_frame(ev)
        return ev

    def ok(self, ev) -> bool:
        return bool(ev.metadata.get("lastActionSuccess"))

    def err(self, ev) -> str:
        return str(ev.metadata.get("errorMessage") or "action failed").strip().splitlines()[0][:200]

    def teleport(self, pose: Pose, record: bool = True):
        x, z, yaw, hor = pose
        ev = self.act("Teleport", record=record, position=dict(x=x, y=self.agent_y, z=z),
                      rotation=dict(x=0, y=yaw, z=0), horizon=max(-30.0, min(60.0, hor)), standing=True)
        if self.ok(ev) and record and self.recording:
            self.trail.append((x, z))
        return ev

    def hold(self, frames: int):
        """Repeat the current view (the recorder re-composites overlays)."""
        if self.recording and self.on_frame:
            for _ in range(frames):
                self.on_frame(self.c.last_event)

    # ------------------------------------------------------------ paths
    def _nearest_node(self, p: Tuple[float, float]):
        return min(self._nodes, key=lambda k: (self._nodes[k][0] - p[0]) ** 2 + (self._nodes[k][1] - p[1]) ** 2)

    def path(self, src: Tuple[float, float], dst: Tuple[float, float]) -> List[Tuple[float, float]]:
        a, b = self._nearest_node(src), self._nearest_node(dst)
        dist, prev, pq = {a: 0.0}, {}, [(0.0, a)]
        while pq:
            d, k = heapq.heappop(pq)
            if k == b:
                break
            if d > dist.get(k, 1e9):
                continue
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if not dx and not dz:
                        continue
                    n = (k[0] + dx, k[1] + dz)
                    if n not in self._nodes:
                        continue
                    if dx and dz and ((k[0] + dx, k[1]) not in self._nodes or (k[0], k[1] + dz) not in self._nodes):
                        continue  # no corner cutting
                    nd = d + (1.4142 if dx and dz else 1.0)
                    if nd < dist.get(n, 1e9):
                        dist[n], prev[n] = nd, k
                        heapq.heappush(pq, (nd, n))
        if b not in dist:
            return [dst]
        keys = [b]
        while keys[-1] != a:
            keys.append(prev[keys[-1]])
        pts = [self._nodes[k] for k in reversed(keys)][1:]
        # Drop collinear points so the robot turns only at corners.
        out: List[Tuple[float, float]] = []
        for p in pts + [dst]:
            if len(out) >= 2:
                (x1, z1), (x2, z2) = out[-2], out[-1]
                if abs((x2 - x1) * (p[1] - z1) - (z2 - z1) * (p[0] - x1)) < 1e-6:
                    out[-1] = p
                    continue
            if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-6:
                out.append(p)
        return out

    def turn_to(self, yaw: float, horizon: Optional[float] = None):
        x, z, cur, hor = self.pose()
        horizon = hor if horizon is None else horizon
        diff = _angle_diff(cur, yaw)
        n = max(1, int(math.ceil(max(abs(diff) / self.turn_deg, abs(horizon - hor) / 10.0))))
        for i in range(1, n + 1):
            self.teleport((x, z, (cur + diff * i / n) % 360, hor + (horizon - hor) * i / n))

    def move_to(self, pose: Pose):
        x, z, yaw, hor = self.pose()
        target = (pose[0], pose[1])
        if math.hypot(target[0] - x, target[1] - z) > 0.05:
            cur = (x, z)
            for wp in self.path(cur, target):
                seg = math.hypot(wp[0] - cur[0], wp[1] - cur[1])
                if seg < 1e-6:
                    continue
                heading = _yaw_to(cur, wp)
                self.turn_to(heading, 15.0)
                n = max(1, int(math.ceil(seg / self.step_m)))
                for i in range(1, n + 1):
                    p = (cur[0] + (wp[0] - cur[0]) * i / n, cur[1] + (wp[1] - cur[1]) * i / n)
                    self.teleport((p[0], p[1], heading, 15.0))
                cur = wp
        self.turn_to(pose[2], pose[3])
        if math.hypot(self.pose()[0] - pose[0], self.pose()[1] - pose[1]) > 0.05:
            self.teleport(pose)  # the in-between frames may have collided; land exactly

    # ------------------------------------------------------------ viewpoints
    def _aim(self, o: Dict[str, Any], p: Tuple[float, float]) -> Tuple[Tuple[float, float], float]:
        bb = o.get("axisAlignedBoundingBox") or {}
        c = bb.get("center") or o["position"]
        s = bb.get("size") or {"x": 0.1, "y": 0.1, "z": 0.1}
        small = footprint_area(o) < 0.15
        q = (c["x"], c["z"]) if small else closest_footprint_point(o, p)
        if not small and o["objectType"] not in LOOK_INTO:
            # aim a little past the near edge, onto the top surface
            d = math.hypot(q[0] - p[0], q[1] - p[1]) or 1.0
            q = (q[0] + (q[0] - p[0]) / d * 0.15, q[1] + (q[1] - p[1]) / d * 0.15)
            ty = c["y"] + s["y"] / 2
        else:
            ty = c["y"]
        return q, ty

    def candidates(self, oid: str, avoid_people: bool = True, max_d: float = 1.05) -> List[Pose]:
        o = self.obj(oid)
        cam_y = self.agent_y + self.cam_offset
        out = []
        for p in self.reachable:
            d = footprint_distance(o, p)
            if not 0.2 <= d <= max_d:
                continue
            near = min((math.hypot(p[0] - s[0], p[1] - s[1]) for s in self.person_spots.values()), default=9)
            if avoid_people and near < 0.45:
                continue
            q, ty = self._aim(o, p)
            hd = max(0.05, math.hypot(q[0] - p[0], q[1] - p[1]))
            hor = math.degrees(math.atan2(cam_y - ty, hd))
            ideal = 0.85 if o["objectType"] in ("Fridge", "Cabinet") else 0.5  # room for the door
            score = abs(d - ideal) + (0.5 if near < 0.8 else 0.0)
            out.append((score, (p[0], p[1], _yaw_to(p, q), max(-30.0, min(60.0, hor)))))
        out.sort(key=lambda t: t[0])
        return [pose for _, pose in out]

    def best_view(self, oid: str, tries: int = 12) -> Tuple[Optional[Pose], bool]:
        """A viewpoint from which THOR sees ``oid``; probed silently. (pose, visible)."""
        start = self.pose()
        first_ok, found = None, None
        for pose in self.candidates(oid)[:tries] or self.candidates(oid, avoid_people=False)[:tries]:
            ev = self.teleport(pose, record=False)
            if not self.ok(ev):
                continue
            first_ok = first_ok or pose
            if self.obj(oid).get("visible"):
                found = pose
                break
        self.teleport(start, record=False)
        return (found, True) if found else (first_ok, False)

    def approach(self, oid: str) -> bool:
        """Walk to a viewpoint for ``oid``. True if THOR reports it visible there."""
        if self.obj(oid).get("visible") and footprint_distance(self.obj(oid), self.pose()[:2]) <= 1.05:
            return True
        pose, visible = self.best_view(oid)
        if pose is None:
            return False
        self.move_to(pose)
        return visible

    def location_pose(self, loc: str) -> Optional[Pose]:
        if loc not in self._loc_pose:
            anchor = self.wm.anchors.get(loc)
            if anchor is None:
                return None
            pose, _ = self.best_view(anchor)
            if pose is None:
                return None
            self._loc_pose[loc] = pose
        return self._loc_pose[loc]

    # ------------------------------------------------------------ people (markers only)
    def place_people(self, people: Dict[str, Dict[str, Any]]):
        """Choose a floor spot per person near their location, in view of the robot
        when it arrives there. THOR has no humans; the recorder draws them."""
        self.people = people
        self.person_spots = {}
        for name, info in people.items():
            loc = info["location"]
            anchor = self.wm.anchors.get(loc)
            vp = self.location_pose(loc)
            if anchor is None or vp is None:
                continue
            o = self.obj(anchor)
            f = (math.sin(math.radians(vp[2])), math.cos(math.radians(vp[2])))
            best, best_s = None, 1e9
            for p in self.reachable:
                d_anchor = footprint_distance(o, p)
                d_vp = math.hypot(p[0] - vp[0], p[1] - vp[1])
                if not (0.3 <= d_anchor <= 1.5) or d_vp < 0.9:
                    continue
                if any(math.hypot(p[0] - s[0], p[1] - s[1]) < 0.6 for s in self.person_spots.values()):
                    continue
                v = ((p[0] - vp[0]) / d_vp, (p[1] - vp[1]) / d_vp)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, v[0] * f[0] + v[1] * f[1]))))
                s = abs(ang - 32) / 25 + abs(d_vp - 1.4) + (5 if ang > 50 else 0)
                if s < best_s:
                    best, best_s = p, s
            if best is None:  # fall back: just beside the robot's viewpoint
                best = (vp[0] + 1.0 * f[1], vp[1] - 1.0 * f[0])
            self.person_spots[name] = best

    # ------------------------------------------------------------ skills
    def run(self, call: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        fn = getattr(self, f"_skill_{call['skill']}", None)
        if fn is None:
            return False, f"no THOR implementation for {call['skill']}"
        try:
            return fn(call)
        except KeyError as e:
            return False, f"THOR object missing: {e}"

    def _skill_navigate(self, call):
        loc = call["location"]
        pose = self.location_pose(loc)
        if pose is None:
            return False, f"there is no {loc.replace('_', ' ')} in this house"
        self.move_to(pose)
        return True, None

    def _skill_pick(self, call):
        oid = self.wm.objects.get(call["object"])
        if oid is None:
            return False, f"{call['object']} is not in this house"
        visible = self.approach(oid)
        ev = self.act("PickupObject", objectId=oid)
        if not self.ok(ev):
            first = self.err(ev)
            ev = self.act("PickupObject", objectId=oid, forceAction=True)
            if not self.ok(ev):
                return False, f"could not pick up {call['object']} ({first})"
            self.notes.append(f"pick {call['object']}: needed forceAction ({first}; visible={visible})")
        return True, None

    def _receptacle(self, loc: str, relation: str) -> Optional[str]:
        if relation == "in" or loc == "fridge":
            return self.wm.containers.get(loc)
        return self.wm.anchors.get(loc)

    def _receptacles(self, loc: str) -> List[str]:
        out = []
        for m in self.wm.members.get(loc, []):
            try:
                if self.obj(m).get("receptacle", True):
                    out.append(m)
            except KeyError:
                pass
        return out

    def _skill_place(self, call):
        loc, rel = call["location"], call.get("relation", "on")
        target = self._receptacle(loc, rel)
        if target is None:
            return False, f"there is no {loc.replace('_', ' ')} to place on in this house"
        tried = [target] + [m for m in self._receptacles(loc) if m != target and rel != "in"]
        first = None
        for rid in tried[:8]:
            self.approach(rid)
            ev = self.act("PutObject", objectId=rid)
            if self.ok(ev):
                return True, None
            first = first or self.err(ev)
            for kw in ({"forceAction": True}, {"forceAction": True, "placeStationary": False}):
                ev = self.act("PutObject", objectId=rid, **kw)
                if self.ok(ev):
                    self.notes.append(f"place {call['object']}: needed forceAction ({first})")
                    return True, None
        return False, f"no room to put {call['object']} at the {loc.replace('_', ' ')} ({first})"

    def _open_close(self, call, action):
        cid = self.wm.containers.get(call["container"])
        if cid is None:
            return False, f"there is no {call['container']} in this house"
        self.approach(cid)
        kw = {"openness": 1.0} if action == "OpenObject" else {}
        ev = self.act(action, objectId=cid, **kw)
        if not self.ok(ev):
            first = self.err(ev)
            ev = self.act(action, objectId=cid, forceAction=True, **kw)
            if not self.ok(ev):
                return False, f"could not {action[:-6].lower()} the {call['container']} ({first})"
        self.hold(4)
        return True, None

    def _skill_open(self, call):
        return self._open_close(call, "OpenObject")

    def _skill_close(self, call):
        return self._open_close(call, "CloseObject")

    def _skill_handover(self, call):
        oid, person = self.wm.objects.get(call["object"]), call["person"]
        spot = self.person_spots.get(person)
        if oid is None or self.held() != oid:
            return False, f"not holding {call['object']} in THOR"
        x, z, _, _ = self.pose()
        if spot:
            # face 20 degrees past the person, so they stand to the right and the
            # object in the hand (bottom centre of the view) stays visible
            self.turn_to((_yaw_to((x, z), spot) - 20) % 360, 5.0)
        for k in range(1, 5):  # extend the arm
            ev = self.act("MoveHeldObject", ahead=0.05 * k, right=0.0, up=0.02 * k, forceVisible=False)
            if not self.ok(ev):
                self.notes.append(f"handover {call['object']}: arm extension skipped ({self.err(ev)})")
                break
        self.hold(8)
        ev = self.act("DisableObject", objectId=oid)  # the person has it now
        if not self.ok(ev):
            self.notes.append(f"handover: DisableObject failed ({self.err(ev)}); dropping instead")
            ev = self.act("DropHandObject", forceAction=True)
            if not self.ok(ev):
                return False, f"could not hand over {call['object']} ({self.err(ev)})"
        self.handed[oid] = person
        self.hold(4)
        return True, None

    def _skill_pour(self, call):
        src, tgt = self.wm.objects.get(call["source"]), self.wm.objects.get(call["target"])
        if src is None or tgt is None or self.held() != src:
            return False, f"not holding {call['source']} in THOR"
        self.approach(tgt)
        for k in range(1, 5):
            ev = self.act("RotateHeldObject", pitch=0, yaw=0, roll=18 * k)
            if not self.ok(ev):
                self.notes.append(f"pour: tilt skipped ({self.err(ev)})")
                break
        ev = self.act("FillObjectWithLiquid", objectId=tgt, fillLiquid="water", forceAction=True)
        if not self.ok(ev):
            self.notes.append(f"pour: {call['target']} not filled in THOR ({self.err(ev)})")
        self.hold(6)
        self.act("MoveHeldObject", ahead=0.0, right=0.0, up=0.0, forceVisible=False)  # resets the tilt
        return True, None

    def _skill_wipe(self, call):
        anchor = self.wm.anchors.get(call["surface"])
        if anchor is None:
            return False, f"there is no {call['surface'].replace('_', ' ')} in this house"
        self.approach(anchor)
        for k in range(8):
            ev = self.act("MoveHeldObject", ahead=0.1, right=0.12 if k % 2 else -0.12, up=-0.1, forceVisible=False)
            if not self.ok(ev):
                self.notes.append(f"wipe: motion skipped ({self.err(ev)})")
                break
        self.act("MoveHeldObject", ahead=0.0, right=0.0, up=0.0, forceVisible=False)
        return True, None

    def _skill_wait(self, call):
        self.hold(int(min(float(call["seconds"]), 3.0) * 6))
        return True, None

    def _skill_stop(self, call):
        self.hold(10)
        return True, None

    # ------------------------------------------------------------ setup helpers (not recorded)
    def silent(self):
        robot = self

        class _Silent:
            def __enter__(self):
                self.prev = robot.recording
                robot.recording = False

            def __exit__(self, *a):
                robot.recording = self.prev
        return _Silent()

    def move_object(self, oid: str, receptacle: str) -> Tuple[bool, Optional[str]]:
        """Move an object to a receptacle off-camera (episode setup or a scripted
        'someone moved it' event). The robot's pose is restored afterwards."""
        if self.held():
            return False, "robot hand is busy"
        start = self.pose()
        with self.silent():
            # forceAction ignores visibility/range, so try from where we stand first (fast)
            ev = self.act("PickupObject", objectId=oid, forceAction=True)
            if not self.ok(ev):
                self.approach(oid)
                ev = self.act("PickupObject", objectId=oid, forceAction=True)
            if not self.ok(ev):
                self.teleport(start, record=False)
                return False, f"pickup failed: {self.err(ev)}"
            loc = next((l for l, ids in self.wm.members.items() if receptacle in ids), None)
            others = [m for m in self._receptacles(loc) if m != receptacle] if loc else []
            for rid in [receptacle] + others[:7]:
                ev = self.act("PutObject", objectId=rid, forceAction=True)
                if self.ok(ev):
                    break
                self.approach(rid)
                for kw in ({"forceAction": True}, {"forceAction": True, "placeStationary": False}):
                    ev = self.act("PutObject", objectId=rid, **kw)
                    if self.ok(ev):
                        break
                if self.ok(ev):
                    break
            else:
                self.act("DropHandObject", forceAction=True)
                self.teleport(start, record=False)
                return False, f"put failed: {self.err(ev)}"
            self.teleport(start, record=False)
        return True, None

    def set_container(self, container: str, open_: bool):
        cid = self.wm.containers.get(container)
        if cid is None or bool(self.obj(cid).get("isOpen")) == open_:
            return
        with self.silent():
            if open_:
                self.act("OpenObject", objectId=cid, openness=1.0, forceAction=True)
            else:
                self.act("CloseObject", objectId=cid, forceAction=True)

    def set_stove(self, on: bool):
        with self.silent():
            for o in list(self.meta["objects"]):
                if o["objectType"] == "StoveKnob" and bool(o.get("isToggled")) != on:
                    self.act("ToggleObjectOn" if on else "ToggleObjectOff", objectId=o["objectId"], forceAction=True)

    # ------------------------------------------------------------ for the recorder
    def draw_info(self) -> Dict[str, Any]:
        m = self.meta
        cam = m.get("cameraPosition") or {"x": m["agent"]["position"]["x"],
                                          "y": self.agent_y + self.cam_offset, "z": m["agent"]["position"]["z"]}
        anchors = {}
        for loc, oid in self.wm.anchors.items():
            try:
                c = (self.obj(oid).get("axisAlignedBoundingBox") or {}).get("center") or self.obj(oid)["position"]
                anchors[loc] = (c["x"], c["z"])
            except KeyError:
                pass
        held = self.held()
        return {
            "camera": (float(cam["x"]), float(cam["y"]), float(cam["z"])),
            "yaw": self.pose()[2], "horizon": self.pose()[3], "fov": float(m.get("fov", 90.0)),
            "robot": self.pose()[:2], "floor_y": self.floor_y, "trail": list(self.trail[-400:]),
            "people": [(n, bool(self.people[n].get("child")), s) for n, s in self.person_spots.items()],
            "anchors": anchors, "holding": self.wm.name_of(held) if held else None,
            "reachable": self.reachable,
        }
