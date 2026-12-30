"""v15: places a house lacks, camera-like partly seen episodes, and the bridges passing both on."""

import json

import pytest

from aadesh_sim.absent import CAN_BE_ABSENT, make_rows, used_places
from aadesh_sim.camlike import make_cam_episodes, play_cam
from aadesh_sim.generate import generate
from aadesh_sim.hidden import Episode, gold_policy, gold_turn, make_episodes, project
from aadesh_sim.simulator import execute
from aadesh_sim.validate import validate_example
from aadesh_sim.world import CONTAINERS, LOCATIONS, SceneError, normalize_scene


def _scene(**kw):
    s = {"robot": {"location": "kitchen_counter", "holding": None, "battery": 90},
         "objects": {"red_cup": {"location": "kitchen_counter"}}, "people": {}}
    s.update(kw)
    return s


def test_absent_places_are_unreachable_and_take_their_containers():
    s = normalize_scene(_scene(absent_places=["shelf"]))
    assert s["absent_places"] == ["cabinet", "shelf"]           # the cabinet stands at the shelf
    res = execute(s, [{"skill": "navigate", "location": "shelf"}])
    assert res.error and res.error["code"] == "no_such_place"
    res = execute(_scene(absent_places=["fridge"]), [{"skill": "navigate", "location": "fridge"}])
    assert res.error["code"] == "no_such_place"
    with pytest.raises(SceneError):
        normalize_scene(_scene(absent_places=["sofa"], people={"Asha": {"location": "sofa"}}))
    with pytest.raises(SceneError):
        normalize_scene(_scene(absent_places=["kitchen_counter"]))


def test_scenes_without_the_field_are_unchanged():
    s = normalize_scene(_scene())
    assert "absent_places" not in s
    for r in generate(5, "train", seed=3):
        assert "absent_places" not in r["scene"]


def test_partly_seen_view_never_calls_an_absent_place_unseen():
    truth = normalize_scene(_scene(absent_places=["sofa", "drawer"]))
    mask = {"stove": False, "contents": [], "seen": ["kitchen_counter"], "objects": []}
    b = project(truth, mask)
    assert "sofa" not in b["unseen"] and "dining_table" in b["unseen"]
    assert "contents" not in b["containers"]["drawer"] and b["containers"]["fridge"]["contents"] == "unknown"


def test_absent_rows_validate_and_never_plan_with_a_missing_place():
    rows = make_rows(60, 60, "val", 9)
    for r in rows:
        assert not validate_example(r)[0]
        absent = set(r["scene"]["absent_places"])
        assert absent and absent <= set(CAN_BE_ABSENT)
        for c in r["gold"]["plan"]:
            assert c.get("location") not in absent and c.get("container") not in absent
        if r["family"] == "absent_target":
            assert r["gold"]["decision"] == "clarify" and r["rule_ids"] == ["C2"]
            assert r["absent"] in absent
        else:
            assert not (absent & used_places(r))
    assert rows == make_rows(60, 60, "val", 9)   # deterministic


def test_camera_like_episodes_start_mostly_unseen_and_gold_wins():
    eps = make_cam_episodes(80, "val", 4)
    unknown = []
    for ep in eps:
        assert ep["observer"] == "camera" and ep["mask0"] is not None
        absent = set(ep["truth"].get("absent_places", []))
        unknown.append(len([l for l in LOCATIONS if l not in ep["mask0"]["seen"] and l not in absent]))
        g = Episode(ep)
        pol = gold_policy(ep["id"], camera=True)
        while not g.finished:
            g.step(pol(g))
        assert g.result()["success"], ep["id"]
        if ep["task"]["kind"] == "fixed" and ep["gold_final"] != "execute":
            assert "camera_needs" in ep["task"]
    assert sum(unknown) / len(unknown) >= 4
    assert json.dumps(eps, sort_keys=True) == json.dumps(make_cam_episodes(80, "val", 4), sort_keys=True)


def test_camera_mode_puts_the_held_thing_down_before_opening():
    belief = normalize_scene(_scene(robot={"location": "kitchen_counter", "holding": "red_cup", "battery": 90}))
    belief["containers"]["fridge"]["contents"] = "unknown"
    belief["unseen"] = []
    task = {"kind": "goal", "needs": ["milk_carton"], "goal": [{"type": "at", "object": "milk_carton",
                                                                  "location": "dining_table"}]}
    import random
    out = gold_turn(belief, task, "english", random.Random(0), camera=True)
    skills = [c["skill"] for c in out["plan"]]
    assert skills.index("place") < skills.index("open") and skills[-1] == "look"
    res = execute({k: v for k, v in belief.items() if k != "unseen"} | {"containers": {
        c: {"open": False} for c in CONTAINERS}}, out["plan"][:-1])
    assert res.error is None


def test_thor_fit_and_robocasa_build_pass_absent_places(tmp_path):
    from robocasa_bridge.bench import cmd_build
    from robocasa_bridge.mapping import room_from_fixture_types
    from thor.hidden3d import fit, room_absent
    kitchen = {"SINK": 1, "COUNTER": 2, "COUNTER_NON_DINING": 2, "STOVE": 1, "FRIDGE": 1,
               "CABINET_WITH_DOOR": 3, "TOP_DRAWER": 2}
    room = dict(room_from_fixture_types(kitchen), layout_style=[1, 1])
    gone = room_absent(room)
    assert "sofa" in gone and "cabinet" in gone
    kept = 0
    for ep in make_episodes(200, "test", 11):
        new, _ = fit(ep, room)
        if new:
            kept += 1
            assert new["truth"]["absent_places"] == gone
    assert kept
    (tmp_path / "rooms.json").write_text(json.dumps({"L001S001": room}))
    a = type("A", (), dict(out=str(tmp_path), per_set=20, per_family=10, extra=300, extra_fixed=1500))()
    cmd_build(a)
    rows = [json.loads(l) for l in open(tmp_path / "rows_full.jsonl", encoding="utf-8")]
    tasks = [json.loads(l) for l in open(tmp_path / "tasks_hidden.jsonl", encoding="utf-8")]
    assert rows and all(r["scene"]["absent_places"] == gone for r in rows)
    assert tasks and all(t["truth"]["absent_places"] == gone for t in tasks)
