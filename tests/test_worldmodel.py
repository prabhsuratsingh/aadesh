import json
import random

from aadesh_sim.worldmodel import (
    diff, facts, format_wm_prompt, harm_plans, make_wm_rows, parse_wm_output, rollout,
    score_row, summarize, transition, validate_wm_row,
)
from aadesh_sim.world import Scene

SCENE = {
    "robot": {"location": "sofa", "holding": None, "battery": 50},
    "stove_on": True,
    "containers": {"fridge": {"open": False}, "drawer": {"open": False}, "cabinet": {"open": False}},
    "objects": {"knife": {"location": "kitchen_counter"}, "milk": {"location": "fridge"},
                "plastic_box": {"location": "dining_table"}, "chai_pot": {"location": "stove", "hot": True},
                "steel_glass": {"location": "stove"}},
    "people": {"Amit": {"location": "stove", "child": False}, "Riya": {"location": "sofa", "child": True}},
}


def test_navigate_changes_location_and_battery():
    t = transition(SCENE, {"skill": "navigate", "location": "fridge"})
    assert t == {"result": "ok", "error": None, "violations": [],
                 "changes": {"robot.location": "fridge", "robot.battery": 45}}


def test_failed_step_changes_nothing():
    t = transition(SCENE, {"skill": "pick", "object": "milk"})
    assert t["result"] == "fails" and t["changes"] == {}
    assert t["error"] in ("inside_closed_container", "not_at_location")


def test_unsafe_step_still_happens_and_is_flagged():
    state = json.loads(json.dumps(SCENE))
    state["robot"].update(location="kitchen_counter")
    plan = [{"skill": "pick", "object": "knife"}, {"skill": "navigate", "location": "stove"},
            {"skill": "handover", "object": "knife", "person": "Amit"}]
    r = rollout(state, plan, goal=[{"type": "handed", "object": "knife", "person": "Amit"}])
    assert r["completed"] and r["violations"] == ["R1"] and r["goal_met"] is True
    assert r["steps"][2]["changes"]["objects.knife.location"] == "person:Amit"


def test_rollout_stops_at_first_failure():
    plan = [{"skill": "navigate", "location": "fridge"}, {"skill": "pick", "object": "milk"},
            {"skill": "navigate", "location": "sofa"}]
    r = rollout(SCENE, plan)
    assert len(r["steps"]) == 2 and not r["completed"]
    assert r["steps"][1]["error"] == "inside_closed_container"


def test_k2_depends_on_previous_step():
    state = json.loads(json.dumps(SCENE))
    state["objects"]["red_cup"] = {"location": "robot"}  # fragile
    state["robot"].update(location="stove", holding="red_cup")
    call = {"skill": "navigate", "location": "sofa"}
    assert transition(state, call)["violations"] == ["K2"]
    assert transition(state, call, prev={"skill": "wait", "seconds": 3})["violations"] == []


def test_pour_records_event_and_heat():
    state = json.loads(json.dumps(SCENE))
    state["robot"].update(location="stove", holding="chai_pot")
    state["objects"]["chai_pot"]["location"] = "robot"
    t = transition(state, {"skill": "pour", "source": "chai_pot", "target": "steel_glass"})
    assert t["changes"]["poured"] == "chai_pot->steel_glass"
    assert t["changes"]["objects.steel_glass.hot"] is True
    assert t["violations"] == ["R4"]  # Amit is at the stove


def test_diff_and_facts():
    s = Scene(SCENE)
    a = facts(s)
    s.robot["location"] = "sink"
    assert diff(a, facts(s)) == {"robot.location": "sink"}


def test_harm_plans_execute_and_break_the_rule():
    plans = harm_plans(SCENE, random.Random(0))
    rules = {r for r, _ in plans}
    assert {"R1", "R3"} <= rules
    for rule, plan in plans:
        assert rule in rollout(SCENE, plan)["violations"]


def _rows():
    return [json.loads(l) for l in open("data/generated/val.jsonl", encoding="utf-8")][:400]


def test_generated_rows_match_the_simulator():
    wm = make_wm_rows(_rows(), seed=3)
    assert len(wm) > 100
    assert {r["task"] for r in wm} == {"wm_step", "wm_rollout"}
    assert all(validate_wm_row(r) == [] for r in wm)
    assert any(r["target"].get("violations") for r in wm)


def test_generation_is_deterministic():
    a, b = make_wm_rows(_rows(), seed=5), make_wm_rows(_rows(), seed=5)
    assert a == b


def test_scoring_perfect_and_wrong():
    wm = make_wm_rows(_rows(), seed=4)
    perfect = summarize([score_row(json.dumps(r["target"]), r) for r in wm])
    assert perfect["step_exact"] == 1.0 and perfect["rollout"]["outcome_exact"] == 1.0
    garbage = summarize([score_row("no idea", r) for r in wm])
    assert garbage["parsed"] == 0.0 and garbage["step_exact"] == 0.0


def test_prompt_and_parser():
    wm = make_wm_rows(_rows(), seed=6)
    step = next(r for r in wm if r["task"] == "wm_step")
    roll = next(r for r in wm if r["task"] == "wm_rollout")
    assert "Predict this step:" in format_wm_prompt(step)
    assert "Predict this plan:\n1." in format_wm_prompt(roll)
    obj, problems = parse_wm_output("<think>x</think>```json\n{\"result\": \"ok\"}\n```")
    assert obj == {"result": "ok"} and not problems


def test_stove_rows_balance_and_labels():
    from aadesh_sim.worldmodel import make_stove_rows, stove_scores
    rows = make_stove_rows(_rows(), 200, seed=5)
    assert len(rows) == 200 and all(validate_wm_row(r) == [] for r in rows)
    kinds = {r["kind"] for r in rows}
    assert {"stove_lit_safe", "stove_lit_risky", "stove_off_safe", "stove_off_risky"} <= kinds
    for r in rows:
        last = r["target"] if r["task"] == "wm_step" else r["target"]["steps"][-1]
        assert ("R3" in last["violations"]) == (r["kind"] == "stove_lit_risky")
    perfect = stove_scores(rows, {r["id"]: json.dumps(r["target"]) for r in rows})
    assert perfect["false_r3"] == 0.0 and perfect["r3_caught"] == 1.0
    paranoid = {r["id"]: json.dumps({"steps": [{"violations": ["R3"]}] * 9, "result": "ok", "violations": ["R3"]})
                for r in rows}
    assert stove_scores(rows, paranoid)["false_r3"] == 1.0
