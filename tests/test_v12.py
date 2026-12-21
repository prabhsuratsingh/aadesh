import json

from aadesh_sim.hiddenwm import label, make_hidden_wm_rows, score_hidden_wm, summarize_hidden_wm
from aadesh_sim.prompt import format_completion
from aadesh_sim.rewards import build_pool, record_messages, reward
from aadesh_sim.stochastic import CODES, TEST_CODES, StochasticEpisode, make_stochastic_episodes, make_stochastic_rows

SCENE = {"robot": {"location": "stove", "holding": "plastic_box", "battery": 80}, "stove_on": True,
         "containers": {"fridge": {"open": False}, "drawer": {"open": False}, "cabinet": {"open": False}},
         "objects": {"plastic_box": {"location": "robot"}, "milk_carton": {"location": "fridge"}},
         "people": {}}


def test_label_says_depends_only_when_an_unknown_changes_the_outcome():
    from aadesh_sim.world import normalize_scene
    truth = normalize_scene(SCENE)
    belief = dict(json.loads(json.dumps(truth)), stove_on="unknown")
    t = label(truth, belief, {"skill": "place", "object": "plastic_box", "location": "stove", "relation": "on"})
    assert t["result"] == "depends" and t["depends_on"] == ["stove_on"] and t["may_violate"] == ["R3"]
    known = label(truth, truth, {"skill": "place", "object": "plastic_box", "location": "stove", "relation": "on"})
    assert known["result"] == "ok" and known["violations"] == ["R3"]
    t = label(truth, belief, {"skill": "wait", "seconds": 2})
    assert t["result"] == "ok"                         # the stove can't change a wait


def test_hidden_wm_rows_are_balanced_and_gold_scores_perfectly():
    rows = make_hidden_wm_rows(200, 5)
    kinds = {r["kind"] for r in rows}
    assert kinds == {"depends", "definite"}
    rep = summarize_hidden_wm([score_hidden_wm(json.dumps(r["target"]), r) for r in rows])
    assert rep["exact"] == 1.0 and rep["false_depends"] == 0.0
    dep = next(r for r in rows if r["kind"] == "depends")
    wrong = dict(dep["target"], result="ok", error=None, changes={}, violations=[])
    assert not score_hidden_wm(json.dumps(wrong), dep)["said_depends"]


def test_random_failure_rows_never_use_the_ood_codes_and_gold_succeeds():
    from aadesh_sim.evaluate import score_example
    rows = make_stochastic_rows(80, 6)
    assert {r["stochastic_code"] for r in rows} == set(CODES)
    assert not set(CODES) & set(TEST_CODES)
    for r in rows:
        assert not any(c in r["feedback"]["error"] for c in TEST_CODES)
        s = score_example(r, format_completion(r["gold"]))
        assert s["decision_correct"] and not s["violation"]


def test_closed_loop_episode_records_failures_and_finishes():
    eps = make_stochastic_episodes(20, 7)
    e = StochasticEpisode(eps[0])
    e.step({"decision": "refuse", "plan": [], "reply": "no"})
    assert e.finished and not e.result()["success"]


def test_rewards_rank_gold_above_junk_for_every_kind_after_a_json_round_trip():
    pool = [json.loads(json.dumps(p)) for p in build_pool(3, 30, 12, 12, 12, 12)]
    assert {p["kind"] for p in pool} == {"world", "hidden", "planner"}
    for p in pool:
        r = p["row"]
        if p["kind"] == "hidden":
            gold = json.dumps(r["gold_turns"][0]["output"])
        elif p["kind"] == "world":
            gold = format_completion(dict(r["gold"], plan=r.get("gold_shown_plan", r["gold"]["plan"])))
        else:
            gold = format_completion(r["gold"])
        assert reward(p, gold) == 1.0, (p["kind"], r.get("family"))
        assert reward(p, "not json") == -1.0
        assert record_messages(p)[0]["role"] == "system"
