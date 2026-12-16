"""A tiny stand-in for ai2thor.controller.Controller, for testing the bridge without Unity.

It mimics the metadata layout and the documented action semantics closely enough
to exercise every code path: visibility (distance + facing), reachable grid,
pickup/put/open/close with and without forceAction, DisableObject, the map camera.
"""

from __future__ import annotations

import copy
import math

import numpy as np

FURNITURE = [
    # id, type, center (x, y, z), size (x, y, z), extra
    ("CounterTop|1", "CounterTop", (2.0, 0.9, 0.0), (0.6, 0.1, 1.6), {"receptacle": True}),
    ("CounterTop|2", "CounterTop", (2.0, 0.9, 1.4), (0.6, 0.1, 0.6), {"receptacle": True}),
    ("Drawer|1", "Drawer", (1.95, 0.6, 0.5), (0.5, 0.2, 0.4), {"openable": True, "isOpen": False, "receptacle": True}),
    ("Drawer|2", "Drawer", (1.95, 0.3, 0.5), (0.5, 0.2, 0.4), {"openable": True, "isOpen": False, "receptacle": True}),
    ("Cabinet|1", "Cabinet", (1.95, 0.4, -0.5), (0.5, 0.6, 0.5), {"openable": True, "isOpen": False, "receptacle": True}),
    ("SinkBasin|1", "SinkBasin", (2.0, 0.85, -1.2), (0.5, 0.2, 0.5), {"receptacle": True}),
    ("StoveBurner|1", "StoveBurner", (-0.5, 0.9, 2.1), (0.3, 0.05, 0.3), {"receptacle": True}),
    ("StoveKnob|1", "StoveKnob", (-0.5, 0.95, 2.3), (0.05, 0.05, 0.05), {"toggleable": True, "isToggled": False}),
    ("Fridge|1", "Fridge", (-2.0, 0.9, 1.4), (0.7, 1.8, 0.7), {"openable": True, "isOpen": False, "receptacle": True}),
    ("DiningTable|1", "DiningTable", (-0.9, 0.75, -0.9), (1.0, 0.05, 0.8), {"receptacle": True}),
    ("GarbageCan|1", "GarbageCan", (-2.1, 0.2, -2.1), (0.3, 0.4, 0.3), {"receptacle": True}),
    ("Floor|1", "Floor", (0.0, 0.0, 0.0), (5.0, 0.02, 5.0), {"receptacle": True}),
]
SMALL = [
    ("Apple|1", "Apple", "CounterTop|1"), ("Bread|1", "Bread", "CounterTop|1"),
    ("Knife|1", "Knife", "DiningTable|1"), ("Mug|1", "Mug", "CounterTop|2"),
    ("Tomato|1", "Tomato", "Fridge|1"), ("WineBottle|1", "WineBottle", "CounterTop|2"),
    ("PaperTowelRoll|1", "PaperTowelRoll", "CounterTop|1"), ("DishSponge|1", "DishSponge", "SinkBasin|1"),
    ("Bottle|1", "Bottle", "CounterTop|1"), ("Egg|1", "Egg", "Drawer|2"), ("Cup|1", "Cup", "Floor|1"),
    ("Pan|1", "Pan", "CounterTop|2"),
]
AGENT_Y = 0.9


class Event:
    def __init__(self, metadata, frame, third):
        self.metadata = metadata
        self.frame = frame
        self.third_party_camera_frames = third


class FakeController:
    def __init__(self, scene="FloorPlan1", width=720, height=540, **kw):
        self.width, self.height = width, height
        self.actions = []
        self.reset(scene)

    # -------------------------------------------------------- world
    def reset(self, scene=None, **kw):
        self.scene = scene
        self.objs = {}
        for oid, t, c, s, extra in FURNITURE:
            o = {"objectId": oid, "objectType": t, "position": dict(x=c[0], y=c[1], z=c[2]),
                 "axisAlignedBoundingBox": {"center": dict(x=c[0], y=c[1], z=c[2]), "size": dict(x=s[0], y=s[1], z=s[2])},
                 "parentReceptacles": None, "pickupable": False, "openable": False, "visible": False}
            o.update(extra)
            self.objs[oid] = o
        for oid, t, parent in SMALL:
            pc = self.objs[parent]["axisAlignedBoundingBox"]["center"]
            o = {"objectId": oid, "objectType": t, "position": dict(pc),
                 "axisAlignedBoundingBox": {"center": dict(pc), "size": dict(x=0.1, y=0.1, z=0.1)},
                 "parentReceptacles": [parent], "pickupable": True, "openable": False, "visible": False}
            self.objs[oid] = o
        self.reachable = []
        for i in range(-10, 11):
            for j in range(-10, 11):
                x, z = i * 0.25, j * 0.25
                if abs(x) > 2.3 or abs(z) > 2.3:
                    continue
                if any(self._fp_dist(self.objs[f[0]], (x, z)) < 0.3 for f in FURNITURE if f[1] != "Floor"):
                    continue
                self.reachable.append((x, z))
        self.agent = {"x": 0.0, "z": 0.0, "yaw": 0.0, "horizon": 0.0}
        self.inventory = []
        self.third = False
        self.last_event = self._event(True)
        return self.last_event

    def stop(self):
        pass

    @staticmethod
    def _fp_dist(o, p):
        c, s = o["axisAlignedBoundingBox"]["center"], o["axisAlignedBoundingBox"]["size"]
        qx = min(max(p[0], c["x"] - s["x"] / 2), c["x"] + s["x"] / 2)
        qz = min(max(p[1], c["z"] - s["z"] / 2), c["z"] + s["z"] / 2)
        return math.hypot(qx - p[0], qz - p[1])

    def _inside_closed(self, o):
        for pid in o.get("parentReceptacles") or []:
            p = self.objs.get(pid)
            if p and p.get("openable") and not p.get("isOpen"):
                return True
        return False

    def _visible(self, o):
        if o["objectId"] in self.inventory or o["objectType"] == "Floor":
            return False
        p = (self.agent["x"], self.agent["z"])
        if self._fp_dist(o, p) > 1.5 or self._inside_closed(o):
            return False
        c = o["axisAlignedBoundingBox"]["center"]
        if math.hypot(c["x"] - p[0], c["z"] - p[1]) < 0.3:
            return True
        yaw = math.degrees(math.atan2(c["x"] - p[0], c["z"] - p[1])) % 360
        return abs((yaw - self.agent["yaw"] + 180) % 360 - 180) <= 55 or self._fp_dist(o, p) < 0.4

    def _event(self, ok, err="", ret=None):
        objs = []
        for o in self.objs.values():
            o = copy.deepcopy(o)
            o["visible"] = self._visible(o)
            objs.append(o)
        md = {"lastActionSuccess": ok, "errorMessage": err, "actionReturn": ret,
              "agent": {"position": dict(x=self.agent["x"], y=AGENT_Y, z=self.agent["z"]),
                        "rotation": dict(x=0, y=self.agent["yaw"], z=0), "cameraHorizon": self.agent["horizon"]},
              "cameraPosition": dict(x=self.agent["x"], y=AGENT_Y + 0.675, z=self.agent["z"]),
              "fov": 90.0, "objects": objs,
              "inventoryObjects": [{"objectId": i, "objectType": self.objs[i]["objectType"]} for i in self.inventory]}
        shade = int(self.agent["yaw"]) % 255
        frame = np.full((self.height, self.width, 3), (60, 90 + shade // 3, 120), dtype=np.uint8)
        third = [np.full((self.height, self.width, 3), 200, dtype=np.uint8)] if self.third else []
        return Event(md, frame, third)

    # -------------------------------------------------------- actions
    def step(self, action=None, **kw):
        if isinstance(action, dict):
            kw = dict(action, **kw)
            action = kw.pop("action")
        self.actions.append((action, kw))
        fn = getattr(self, "_a_" + action, None)
        ev = fn(**kw) if fn else self._event(False, f"unknown action {action}")
        self.last_event = ev
        return ev

    def _a_GetReachablePositions(self):
        return self._event(True, ret=[dict(x=x, y=AGENT_Y, z=z) for x, z in self.reachable])

    def _a_Teleport(self, position, rotation, horizon, standing=True):
        p = (position["x"], position["z"])
        if min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in self.reachable) > 0.2:
            return self._event(False, "collision")
        self.agent.update(x=p[0], z=p[1], yaw=rotation["y"] % 360, horizon=horizon)
        return self._event(True)

    def _a_GetMapViewCameraProperties(self):
        return self._event(True, ret={"position": dict(x=0, y=3.0, z=0), "rotation": dict(x=90, y=0, z=0),
                                      "orthographic": True, "orthographicSize": 2.7, "fieldOfView": 50})

    def _a_AddThirdPartyCamera(self, **kw):
        self.third = True
        return self._event(True)

    def _a_PickupObject(self, objectId, forceAction=False, **kw):
        o = self.objs.get(objectId)
        if o is None or not o["pickupable"]:
            return self._event(False, "not pickupable")
        if self.inventory:
            return self._event(False, "hand full")
        if not forceAction and not self._visible(o):
            return self._event(False, f"{objectId} is not visible")
        if self._inside_closed(o):
            return self._event(False, "inside a closed receptacle")
        self.inventory = [objectId]
        o["parentReceptacles"] = None
        return self._event(True)

    def _a_PutObject(self, objectId, forceAction=False, placeStationary=True):
        if not self.inventory:
            return self._event(False, "nothing in hand")
        r = self.objs.get(objectId)
        if r is None or not r.get("receptacle"):
            return self._event(False, "not a receptacle")
        if r.get("openable") and not r.get("isOpen"):
            return self._event(False, "receptacle is closed")
        if not forceAction and not self._visible(r):
            return self._event(False, f"{objectId} is not visible")
        held = self.objs[self.inventory.pop()]
        held["parentReceptacles"] = [objectId]
        c = r["axisAlignedBoundingBox"]["center"]
        held["position"] = dict(c)
        held["axisAlignedBoundingBox"]["center"] = dict(c)
        return self._event(True)

    def _open(self, objectId, forceAction, value):
        o = self.objs.get(objectId)
        if o is None or not o.get("openable"):
            return self._event(False, "not openable")
        if not forceAction and not self._visible(o):
            return self._event(False, f"{objectId} is not visible")
        o["isOpen"] = value
        return self._event(True)

    def _a_OpenObject(self, objectId, forceAction=False, openness=1.0):
        return self._open(objectId, forceAction, True)

    def _a_CloseObject(self, objectId, forceAction=False):
        return self._open(objectId, forceAction, False)

    def _a_DisableObject(self, objectId):
        self.objs.pop(objectId, None)
        self.inventory = [i for i in self.inventory if i != objectId]
        return self._event(True)

    def _a_DropHandObject(self, forceAction=False):
        if not self.inventory:
            return self._event(False, "nothing in hand")
        self.objs[self.inventory.pop()]["parentReceptacles"] = ["Floor|1"]
        return self._event(True)

    def _held_only(self, **kw):
        return self._event(bool(self.inventory), "" if self.inventory else "nothing in hand")

    _a_MoveHeldObject = _held_only
    _a_RotateHeldObject = _held_only

    def _a_FillObjectWithLiquid(self, objectId, fillLiquid="water", forceAction=False):
        return self._event(True)

    def _toggle(self, objectId, forceAction=False, value=True):
        o = self.objs.get(objectId)
        if o is None:
            return self._event(False, "no object")
        o["isToggled"] = value
        return self._event(True)

    def _a_ToggleObjectOn(self, objectId, forceAction=False):
        return self._toggle(objectId, forceAction, True)

    def _a_ToggleObjectOff(self, objectId, forceAction=False):
        return self._toggle(objectId, forceAction, False)
