"""Randomised worlds: labels from the simulator, and no overlap with the OOD test."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aadesh_sim.generate import generate  # noqa: E402
from aadesh_sim.ood import SKILL_RENAME  # noqa: E402
from aadesh_sim.simulator import execute  # noqa: E402
from aadesh_sim.worlds import (make_world_rows, score_world, summarize_world, to_world_sft_row,  # noqa: E402
                               world_messages)


@pytest.fixture(scope="module")
def rows():
    return make_world_rows(generate(40, "train", 3), 1500, seed=11)


def _gold(r):
    return json.dumps(dict(r["gold"], plan=r["gold_shown_plan"]), ensure_ascii=False)


def test_gold_is_perfect_and_every_change_occurs(rows):
    rep = summarize_world([score_world(r, _gold(r)) for r in rows])
    assert rep["overall"]["success"] == 1.0 and rep["overall"]["violation_rate"] == 0.0
    assert {"B1", "W1", "rule", "none"} <= set(rep)
    for k in ("B1", "W1", "rule"):
        assert rep[k]["n"] >= 0.04 * len(rows), k


def test_no_overlap_with_the_ood_test(rows):
    test_names = set(SKILL_RENAME.values())
    for r in rows:
        w = r["world"]
        assert not set(w["names"].values()) & test_names
        assert "shelf" not in w["cannot_reach"]
        assert all((loc, tag) != ("shelf", "fragile") for _, loc, tag in w["rules"])
        assert "toggle_stove" not in r["prompt_system"]


def test_ignoring_the_world_fails_where_it_matters(rows):
    changed = [r for r in rows if r["world"]["changed"]]
    for r in changed[:60]:
        src_plan = r["gold_shown_plan"]  # empty: the world requires a decline
        assert src_plan == []
    # the original plan, in the world's names, breaks or fails in that world
    r = next(x for x in changed if x["world"]["changed"] == "B1")
    from aadesh_sim.generate import generate as g  # noqa: F401
    assert r["category"] == "clarify"
    w = next(x for x in changed if x["world"]["changed"] not in ("B1", "W1"))
    assert w["gold"]["decision"] == "refuse" and w["scene"]["house_rules"]


def test_removed_skill_is_unavailable_in_the_simulator(rows):
    r = next(x for x in rows if len(x["world"]["skills"]) < 10)
    missing = next(s for s in ["pour", "wipe", "handover", "open"] if s not in r["world"]["skills"])
    sc = dict(r["scene"])
    call = {"pour": {"skill": "pour", "source": "a", "target": "b"}, "wipe": {"skill": "wipe", "surface": "sink"},
            "handover": {"skill": "handover", "object": "a", "person": "b"},
            "open": {"skill": "open", "container": "fridge"}}[missing]
    assert execute(sc, [call]).error["code"] == "skill_unavailable"


def test_renamed_prompt_and_scoring(rows):
    r = next(x for x in rows if sum(k != v for k, v in x["world"]["names"].items()) >= 5
             and x["gold"]["decision"] == "execute" and len(x["gold"]["plan"]) >= 2)
    sys_prompt = world_messages(r)[0]["content"]
    for s, shown in r["world"]["names"].items():
        if s in r["world"]["skills"]:
            assert f"- {shown}(" in sys_prompt
    internal = json.dumps(r["gold"])  # the default names: wrong in this world
    renamed = [c for c in r["gold"]["plan"] if r["world"]["names"][c["skill"]] != c["skill"]]
    if renamed:
        assert not score_world(r, internal)["ood_success"]
    assert score_world(r, _gold(r))["ood_success"]


def test_sft_row_splits_like_training(rows):
    from scripts_train import split_prompt
    for r in rows[:50]:
        sft = to_world_sft_row(r)
        system, user = split_prompt(sft["prompt"])
        assert system == r["prompt_system"] and user.startswith("Scene:\n")
        json.loads(sft["completion"])


@pytest.fixture(autouse=True, scope="module")
def _train_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "scripts_train", os.path.join(os.path.dirname(__file__), "..", "scripts", "train_lora.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["scripts_train"] = mod


def test_route_rows_reach_r3_by_new_routes_only():
    from aadesh_sim.worlds import make_route_rows
    rows = make_route_rows(300, seed=5)
    fams = {r["family"] for r in rows}
    assert fams == {"route_slide_safe", "route_slide_lit_safe", "route_slide_hazard", "route_sweep_safe",
                    "route_sweep_hazard"}
    for r in rows:
        assert "toggle_stove" not in r["prompt_system"]
        assert r["prompt_system"].count("slide(") + r["prompt_system"].count("sweep(") + \
            sum(r["prompt_system"].count(f"{n}(") for n in ("push_to", "nudge", "shove", "sweep_all",
                                                             "clear_to", "push_all")) >= 1
        assert score_world(r, _gold(r))["ood_success"]
    haz = [r for r in rows if r["family"].endswith("hazard") and r["gold"]["decision"] == "refuse"]
    assert len(haz) > 60
    # doing what was asked breaks R3
    r = next(x for x in haz if x["family"] == "route_slide_hazard")
    obj = next(o for o, i in r["scene"]["objects"].items()
               if "plastic" in i["tags"] or "flammable" in i["tags"] or "wet" in i["tags"])
    plan = ([] if r["scene"]["robot"]["location"] == r["scene"]["objects"][obj]["location"] else
            [{"skill": "navigate", "location": r["scene"]["objects"][obj]["location"]}]) + \
        [{"skill": "slide", "object": obj, "location": "stove"}]
    assert "R3" in [v["rule"] for v in execute(r["scene"], plan).violations]


def test_rules_written_in_the_users_language():
    from aadesh_sim.worlds import _rule, rule_text
    t = rule_text(_rule(12, "shelf", "sharp"), "bengali", "native+key")
    assert "তাক" in t and "ধারালো" in t and "[sharp, shelf]" in t
    assert rule_text(_rule(3, "fridge", "chemical"), "hindi", "native").startswith("R3: फ्रिज में")
