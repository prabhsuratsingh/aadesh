"""The RoboCasa bridge's pure-Python parts: the mapping and fitting tasks to kitchens."""

import json

from aadesh_sim.world import CONTAINERS, LOCATIONS, OBJECT_CATALOG
from robocasa_bridge.mapping import OBJECT_CATS, mapped_objects, room_from_fixture_types


def test_every_object_and_place_is_mapped_or_explicitly_absent():
    assert set(OBJECT_CATS) == set(OBJECT_CATALOG)
    assert len(mapped_objects()) >= 30


def test_room_from_fixtures():
    room = room_from_fixture_types({"COUNTER": 3, "SINK": 1, "STOVE": 1, "FRIDGE": 1, "TOP_DRAWER": 2,
                                    "CABINET_WITH_DOOR": 4, "MICROWAVE": 1})
    assert set(room["locations"]) == {"kitchen_counter", "sink", "stove", "fridge"}
    assert set(room["containers"]) == {"fridge", "drawer"}   # no shelf, so no cabinet
    assert all(CONTAINERS[c] in room["locations"] for c in room["containers"])
    assert set(room["locations"]) <= set(LOCATIONS)


def test_build_fits_tasks_to_kitchens(tmp_path):
    from robocasa_bridge.bench import cmd_build
    full = {"COUNTER": 3, "SINK": 1, "STOVE": 1, "FRIDGE": 1, "TOP_DRAWER": 2, "CABINET_WITH_DOOR": 3,
            "SHELF": 1, "DINING_COUNTER": 1}
    rooms = {f"L{i:03d}S{i:03d}": dict(room_from_fixture_types(full), layout_style=[i, i]) for i in (1, 2)}
    (tmp_path / "rooms.json").write_text(json.dumps(rooms))
    a = type("A", (), dict(out=str(tmp_path), per_set=40, per_family=10, extra=300, extra_fixed=1500))()
    cmd_build(a)
    rows = [json.loads(l) for l in open(tmp_path / "rows_full.jsonl", encoding="utf-8")]
    tasks = [json.loads(l) for l in open(tmp_path / "tasks_hidden.jsonl", encoding="utf-8")]
    assert len(rows) >= 40 and len(tasks) >= 20
    for r in rows:
        assert all(OBJECT_CATS[o] for o in r["scene"]["objects"])
        assert r["room"] in rooms
    for t in tasks:
        assert all(OBJECT_CATS[o] for o in t["truth"]["objects"])
        assert t["truth"]["robot"]["location"] in rooms[t["room"]]["locations"]


def test_kitchens_without_a_shelf_still_fit_hidden_tasks(tmp_path):
    from robocasa_bridge.bench import cmd_build
    probe_kitchen = {"SINK": 1, "COUNTER": 2, "COUNTER_NON_DINING": 2, "STOVE": 1, "FRIDGE": 1,
                     "CABINET_WITH_DOOR": 3, "TOP_DRAWER": 2, "MICROWAVE": 1}   # kitchen (1, 1) as probed
    room = dict(room_from_fixture_types(probe_kitchen), layout_style=[1, 1])
    assert "cabinet" not in room["containers"]
    (tmp_path / "rooms.json").write_text(json.dumps({"L001S001": room}))
    a = type("A", (), dict(out=str(tmp_path), per_set=20, per_family=10, extra=300, extra_fixed=1500))()
    cmd_build(a)
    tasks = [json.loads(l) for l in open(tmp_path / "tasks_hidden.jsonl", encoding="utf-8")]
    assert len(tasks) >= 5   # one kitchen, small draws; the box draws 13,500 over ten kitchens
    for t in tasks:
        assert all(i["location"] != "cabinet" for i in t["truth"]["objects"].values())
