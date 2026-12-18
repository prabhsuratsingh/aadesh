"""Per-view perception data: labels from THOR, parsing, merging, scoring (fake room)."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from thor import perception_data as PD  # noqa: E402


def _fake():
    from fake_thor import FakeController
    c = FakeController()
    orig = c.reset
    c.reset = lambda scene=None, **kw: orig()
    return c


def test_splits_are_disjoint_and_cover_the_bench_rooms():
    sets = [set(v) for v in PD.SPLITS.values()]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]
    assert len(PD.TRAIN_ROOMS) == 24 and len(PD.VAL_ROOMS) == 6 and len(PD.TEST_ROOMS) == 30


def test_capture_labels_parse_and_score(tmp_path):
    c = _fake()
    os.makedirs(tmp_path / "images")
    recs = PD.capture_room(c, "FloorPlan2", 0, str(tmp_path / "images"), jitter=1)
    assert recs and all(os.path.exists(tmp_path / "images" / r["image"]) for r in recs)
    assert any(r["label"]["objects"] for r in recs)
    for r in recs:
        for name, e in r["label"]["objects"].items():
            assert e["on"] in PD.LOCATIONS or e["on"] in PD.CONTAINERS
    # a perfect answer scores perfectly; an empty one finds nothing
    preds = {r["id"]: PD.answer_text(r["label"]) for r in recs}
    rep = PD.score_views(recs, preds)
    assert rep["object_recall"] == 1.0 and rep["object_precision"] == 1.0 and rep["views_exactly_right"] == 1.0
    assert PD.score_views(recs, {r["id"]: "{}" for r in recs})["object_recall"] == 0.0


def test_parse_view_salvages_and_filters():
    raw = '```json\n{"objects": {"apple": "sink", "toaster": "sink", "knife": "moon"}, "stove_on": true, "open": {"fridge": fa'
    p = PD.parse_view(raw)
    assert p["objects"] == {"apple": "sink"} and p["stove_on"] is True
    assert PD.parse_view('{"objects": {"apple": "sink"}, "stove_on": null, "open": {"fridge": true}}') == \
        {"objects": {"apple": "sink"}, "points": {}, "stove_on": None, "open": {"fridge": True}}
    v2 = PD.parse_view('{"objects": {"apple": {"at": [512, 1200], "on": "sink"}, "knife": {"at": [10, 20], "on": "moon"}}}')
    assert v2["objects"] == {"apple": "sink", "knife": None} or v2["objects"] == {"apple": "sink"} or "knife" in v2["points"]
    assert v2["points"]["apple"] == [512.0, 1000.0]
    broken = '{"objects": {"apple": {"at": [100, 200], "on": "sink"}, "bowl": {"at": [300, 400], "on": "dining_table"}, "fork": {"at'
    b = PD.parse_view(broken)
    assert b["objects"] == {"apple": "sink", "bowl": "dining_table"} and b["points"]["bowl"] == [300.0, 400.0]


def test_merge_votes_and_flags():
    views = [{"objects": {"apple": "sink", "knife": "dining_table"}, "stove_on": None, "open": {}},
             {"objects": {"apple": "kitchen_counter"}, "stove_on": True, "open": {"fridge": False}},
             {"objects": {"apple": "kitchen_counter"}, "stove_on": False, "open": {"fridge": True}}]
    m = PD.merge_views(views)
    assert m["objects"] == {"apple": {"location": "kitchen_counter"}, "knife": {"location": "dining_table"}}
    assert m["stove_on"] is True and m["containers"]["fridge"]["open"] is True


def test_prompt_is_the_same_for_training_and_inference(tmp_path):
    c = _fake()
    os.makedirs(tmp_path / "images")
    recs = PD.capture_room(c, "FloorPlan4", 1, str(tmp_path / "images"), jitter=0)
    with open(tmp_path / "views.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    class A:
        out = str(tmp_path)
    PD.cmd_export(A())
    rows = [json.loads(l) for l in open(tmp_path / "train_sft.jsonl")]
    assert rows and rows[0]["prompt"] == PD.view_prompt(recs[0]["location"])
    assert json.loads(rows[0]["answer"]) == PD.answer_label(recs[0]["label"])
