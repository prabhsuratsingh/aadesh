"""The RoboCasa recorder and the reel builder, against a stand-in kitchen (no RoboCasa needed)."""
import json
import os
import subprocess
import sys
import zlib

import numpy as np
import pytest

pytest.importorskip("imageio")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "demo_inputs", "robocasa")


def _load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def test_picker_covers_kinds_and_languages():
    from thor.record_hidden import pick_auto
    for path in (os.path.join(D, "hidden_v15.jsonl"), os.path.join(ROOT, "demo_inputs", "thor_hidden", "results_v15.jsonl")):
        rows = _load(path)
        ids = pick_auto(rows, 8)
        byid = {r["id"]: r for r in rows}
        assert len(ids) == 8 and len(set(ids)) == 8
        assert all(byid[i]["success"] for i in ids)
        assert len({byid[i]["language"] for i in ids}) >= 5


def test_robocasa_recording_and_reel(tmp_path, monkeypatch):
    import robocasa_bridge.bench as bench
    import robocasa_bridge.record as rec
    from aadesh_sim.hidden import gold_policy
    from aadesh_sim.world import CONTAINERS, LOCATIONS
    from thor.render import Fonts

    class Sim:
        def render(self, width, height, camera_name, segmentation=False):
            a = np.zeros((height, width, 3), np.uint8)
            a[..., 0] = zlib.crc32(camera_name.encode()) % 255
            return a

    class Br:
        camera, sim = "robot0_robotview", Sim()

        def __init__(self, truth):
            gone = set(truth.get("absent_places", []))
            self.place_fx = {l: 1 for l in LOCATIONS if l not in gone}
            self.cont_fx = {c: 1 for c in CONTAINERS if c not in gone}
            self.here = truth["robot"]["location"]

        def _has_camera(self, c):
            return c in ("robot0_agentview_center", "robot0_robotview")

        def view(self):
            return {"locations": [self.here], "stove": self.here == "stove",
                    "containers": [c for c, l in CONTAINERS.items() if l == self.here], "visible": set()}

        def go(self, l):
            self.here = l
            return True, None

        def run(self, c):
            if c.get("skill") == "navigate":
                self.here = c["location"]
            return True, None

    class Env:
        def close(self):
            pass

    def arrange(rooms, room, truth, seed):
        e = Env()
        e.objects = {o: o for o in truth["objects"]}
        b = Br(truth)
        b.env = e
        return e, b

    monkeypatch.setattr(bench, "arrange", arrange)
    task = next(t for t in _load(os.path.join(D, "tasks_hidden.jsonl")) if t["family"] == "stove")
    state = {}
    Orig = rec.Episode

    class Ep(Orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            state["g"] = self

    monkeypatch.setattr(rec, "Episode", Ep)
    pol = gold_policy(task["id"], camera=True)

    def ask(msgs):
        out = pol(state["g"])
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    out = tmp_path / "rc"
    r = rec.record(task, {}, ask, str(out), Fonts(None), 10)
    assert r["status"] == "ok" and r["success"] and os.path.getsize(r["video"]) > 0 and r["stills"]
    json.dump([r], open(out / "episodes.json", "w"))
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_reel.py"), "--thor", str(out),
                    "--robocasa", str(out), "--out", str(tmp_path / "reel"), "--per-sim", "1"], check=True)
    assert (tmp_path / "reel" / "aadesh_reel.mp4").stat().st_size > 0
    assert (tmp_path / "reel" / "paper" / "robocasa.png").exists()
