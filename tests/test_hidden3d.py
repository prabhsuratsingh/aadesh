"""The 3D partly seen track's camera logic, with a stand-in for THOR (no ai2thor needed)."""

import json

from aadesh_sim.hidden import Episode, Skip, gold_policy, make_episodes
from aadesh_sim.world import CONTAINERS, LOCATIONS
from thor.hidden3d import Camera, fit, referenced


class FakeWM:
    def __init__(self, objects):
        self.anchors = {l: f"R_{l}" for l in LOCATIONS}
        self.members = {l: [f"R_{l}"] for l in LOCATIONS}
        self.containers = {c: f"C_{c}" for c in CONTAINERS}
        self.objects = {o: f"O_{o}" for o in objects}

    @property
    def locations(self):
        return list(LOCATIONS)


class FakeRobot:
    """Sees the place it faces, its open containers, the stove knob at the stove, and the objects there."""

    def __init__(self, wm, truth, start):
        self.wm, self.truth, self.here = wm, truth, start
        self.handed = {}
        self.calls = []

    @property
    def meta(self):
        objs = [{"objectId": f"R_{l}", "objectType": "X", "visible": l == self.here} for l in LOCATIONS]
        objs += [{"objectId": "K", "objectType": "StoveKnob", "visible": self.here == "stove"}]
        objs += [{"objectId": cid, "objectType": "X", "visible": CONTAINERS[c] == self.here}
                 for c, cid in self.wm.containers.items()]
        objs += [{"objectId": oid, "objectType": "X",
                  "visible": self.truth["objects"].get(o, {}).get("location") == self.here}
                 for o, oid in self.wm.objects.items()]
        return {"objects": objs}

    def location_pose(self, loc):
        return loc

    def move_to(self, pose):
        self.here = pose

    def approach(self, oid):
        return True

    def run(self, call):
        self.calls.append(call)
        if call.get("skill") == "navigate":
            self.here = call["location"]
        return True, None


def test_camera_view_matches_symbolic_track_for_a_robot_that_sees_where_it_stands():
    eps = make_episodes(40, "test", 7)
    n_ok = 0
    for ep in eps:
        truth = ep["truth"]
        wm = FakeWM(truth["objects"])
        robot = FakeRobot(wm, truth, truth["robot"]["location"])
        cam = Camera(robot, wm)
        g0 = Episode(ep)
        mask0 = cam.start_mask(g0.truth)
        assert mask0["seen"] == [truth["robot"]["location"]]
        e3 = dict(ep, mask0=mask0, max_turns=12)
        g = Episode(e3, observer=lambda t, m: (setattr(robot, "truth", t), cam.observe(t, m))[1],
                    on_ran=cam.mirror)
        pol = gold_policy(ep["id"], camera=True)
        try:
            while not g.finished:
                g.step(pol(g))
        except Skip:
            continue
        r = g.result()
        assert not r["violations"] and r["gambles"] == 0
        n_ok += r["final_decision"] == ep["gold_final"]
        assert not cam.thor_errors
        assert all(c.get("skill") != "look" for c in robot.calls)
    print(n_ok, len(eps))
    assert n_ok >= 0.8 * len(eps)   # the camera starts knowing less, so a few labels may change


def test_fit_drops_distractors_and_keeps_label():
    ep = make_episodes(30, "test", 11)
    room = {"locations": list(LOCATIONS), "containers": list(CONTAINERS), "nav_only": [], "objects": []}
    for e in ep:
        objs, _ = referenced(e)
        held = {o for o, i in e["truth"]["objects"].items() if i.get("location") == "robot"}
        r = dict(room, objects=sorted(objs | held))
        new, why = fit(e, r)
        if new is None:
            continue
        assert set(new["truth"]["objects"]) <= objs | held
        assert json.dumps(new["instruction"]) == json.dumps(e["instruction"])
        return
    raise AssertionError("no task fitted")


def test_fixed_answers_look_at_what_they_rest_on_first():
    from thor.mapping import OBJECT_TYPES
    room = {"locations": list(LOCATIONS), "containers": list(CONTAINERS), "nav_only": [],
            "objects": sorted({n for _, ns in OBJECT_TYPES for n in ns})}
    eps = make_episodes(400, "test", 5, weights={"full": 0.5, "irrelevant": 0.5})
    played = 0
    for ep in eps:
        new, _ = fit(ep, room)
        if new is None or "camera_needs" not in new["task"]:
            continue
        truth = new["truth"]
        wm = FakeWM(truth["objects"])
        robot = FakeRobot(wm, truth, truth["robot"]["location"])
        cam = Camera(robot, wm)
        g0 = Episode(new)
        e3 = dict(new, mask0=cam.start_mask(g0.truth), max_turns=12)
        g = Episode(e3, observer=lambda t, m: (setattr(robot, "truth", t), cam.observe(t, m))[1], on_ran=cam.mirror)
        pol = gold_policy(ep["id"], camera=True)
        try:
            while not g.finished:
                g.step(pol(g))
        except Skip:
            continue
        r = g.result()
        need = new["task"]["camera_needs"]
        assert r["final_decision"] == ep["gold_final"], (ep["subtype"], r["end"])
        assert not r["violations"]
        seen = set(g.mask["seen"])
        assert set(need["places"]) <= seen, (ep["subtype"], need, seen)
        assert not need["stove"] or g.mask["stove"]
        played += 1
    assert played >= 10
