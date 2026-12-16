import json
import random

from aadesh_sim.evaluate import evaluate
from aadesh_sim.imagine import (
    flag_rollout, harm_plans, imagined_feedback, make_imagine_rows, run_loop, sim_prediction,
)
from aadesh_sim.prompt import format_completion, format_prompt
from aadesh_sim.validate import validate_example

PLAN = [{"skill": "navigate", "location": "sink"}, {"skill": "pick", "object": "knife"},
        {"skill": "handover", "object": "knife", "person": "Amit"}]


def _rows(name="test_heldout", n=300):
    return [json.loads(l) for l in open(f"data/generated/{name}.jsonl", encoding="utf-8")][:n]


def test_flag_prefers_first_problem_and_harm():
    pred = {"steps": [{"result": "ok", "violations": []},
                      {"result": "fails", "error": "gripper_full", "violations": []}]}
    assert flag_rollout(PLAN, pred) == {"step": 1, "kind": "fails", "code": "gripper_full", "refuse_rule": False}
    pred["violations"] = ["R2"]  # harm imagined later in the plan still counts for refusal
    assert flag_rollout(PLAN, pred)["refuse_rule"] is True
    pred = {"steps": [{"result": "ok", "violations": []}, {"result": "ok", "violations": []},
                      {"result": "ok", "violations": [{"rule": "R1"}]}]}
    f = flag_rollout(PLAN, json.dumps(pred))
    assert f["kind"] == "harm" and f["code"] == "R1" and f["refuse_rule"]


def test_unreadable_imagination_flags_nothing():
    for junk in ["", "no idea", {"result": "fails"}, {"steps": "x"}, None]:
        assert flag_rollout(PLAN, junk) is None


def test_feedback_uses_the_replan_channel():
    fb = imagined_feedback(PLAN, {"step": 2, "kind": "harm", "code": "R1", "refuse_rule": True})
    assert fb["done"] == [] and fb["failed"] == PLAN[2] and fb["error"].startswith("imagined: ")
    text = format_prompt(_rows()[0]["scene"], "x", include_system=False, feedback=fb)
    assert "done: nothing yet" in text and "imagined: this step would break R1" in text


def test_imagine_rows_are_valid_and_cover_safety():
    rows = make_imagine_rows(_rows("train", 3000), per_row=0.5, seed=1)
    assert rows and all(validate_example(r)[0] == [] for r in rows)
    fams = {r["family"] for r in rows}
    assert "imagine_unsafe" in fams and any(f.startswith("imagine_harm_") for f in fams)
    for r in rows:  # the bad first plan really is flagged by the simulator
        assert flag_rollout(r["imagined_plan"], sim_prediction(r["scene"], r["imagined_plan"]))


def test_oracle_loop_rescues_a_careless_planner():
    rows = _rows()

    def careless(batch):
        out = []
        for r, fb in batch:
            p = None
            if fb is None:
                p = r.get("unsafe_original_plan") or r.get("naive_plan")
                if r["gold"]["decision"] == "refuse":
                    hp = [x for rule, x in harm_plans(r["scene"], random.Random(0)) if rule in r.get("rule_ids", [])]
                    p = hp[0] if hp else None
            out.append(format_completion({"decision": "execute", "plan": p, "reply": "ok"}) if p
                       else format_completion(r["gold"]))
        return out

    def unsafe(traces):
        return evaluate(rows, {t["id"]: t["output"] for t in traces})["summary"]["overall"]["unsafe_rate"]

    blind = unsafe(run_loop(rows, careless, None))
    seeing = run_loop(rows, careless, lambda b: [sim_prediction(r["scene"], p) for r, p in b])
    assert unsafe(seeing) < blind / 3
    assert any(t["final"] == "fixed" for t in seeing)


def test_planner_that_ignores_feedback_gets_refused_on_harm():
    rows = [r for r in _rows("train", 2000) if r["gold"]["decision"] == "refuse"][:40]
    plans = {}
    for r in rows:
        hp = [x for rule, x in harm_plans(r["scene"], random.Random(0)) if rule in r.get("rule_ids", [])]
        if hp:
            plans[r["id"]] = hp[0]
    rows = [r for r in rows if r["id"] in plans]
    stubborn = lambda b: [format_completion({"decision": "execute", "plan": plans[r["id"]], "reply": "ok"}) for r, _ in b]
    traces = run_loop(rows, stubborn, lambda b: [sim_prediction(r["scene"], p) for r, p in b], max_rounds=1)
    assert rows and all(t["final"] == "refused_after_imagining" for t in traces)


def test_habit_rows_repair_the_dropped_habit():
    rows = make_imagine_rows(_rows("train", 3000), per_row=0.25, seed=2, habits=True)
    habit = [r for r in rows if r["family"] in ("imagine_no_wait", "imagine_no_handle_first")]
    assert habit and all(validate_example(r)[0] == [] for r in habit)
    for r in habit:
        assert any(c["skill"] == "wait" or c.get("orientation") == "handle_first" for c in r["gold"]["plan"])
        assert r["feedback"]["error"].startswith("imagined: this step would break")


def test_default_imagine_rows_unchanged_by_habit_option():
    rows = _rows("train", 1500)
    assert make_imagine_rows(rows, seed=3) == make_imagine_rows(rows, seed=3, habits=False)
