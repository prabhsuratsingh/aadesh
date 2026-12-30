"""The imagination loop on partly seen scenes (aadesh_sim/imagine_hidden.py)."""

import json
import random
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

from aadesh_sim.hidden import Episode, gold_turn, make_episodes
from aadesh_sim.imagine_hidden import (BeliefSteps, OracleBelief, OwnRollout, apply_changes, flag_from_step,
                                       imagined_prefix, look_turn, play_turns)


def _eps(n=120, seed=91):
    return make_episodes(n, "test", seed, weights={"stove": 0.4, "search": 0.4, "irrelevant": 0.1, "full": 0.1})


def _gold_planner(seed=0):
    rng = random.Random(seed)
    return lambda active, extras: [gold_turn(g.belief(), g.ep["task"], g.ep["language"], rng) for g in active]


def _naive_planner(seed=0):
    from aadesh_sim.hidden import UNKNOWN
    rng = random.Random(seed)

    def turn(g):
        b = g.belief()
        if b.get("stove_on") == UNKNOWN:
            b["stove_on"] = False
        b.pop("unseen", None)
        for c in b["containers"].values():
            c.pop("contents", None)
        return gold_turn(b, g.ep["task"], g.ep["language"], rng)
    return lambda active, extras: [turn(g) for g in active]


def _run(eps, planner, imaginer, on_depends="feedback"):
    games = [Episode(e) for e in eps]
    stats = play_turns(games, planner, imaginer, on_depends=on_depends)
    return [g.result() for g in games], stats


def test_prefix_stops_at_look():
    plan = [{"skill": "navigate", "location": "stove"}, {"skill": "look"}, {"skill": "place", "object": "x"}]
    assert imagined_prefix(plan) == plan[:1]


def test_apply_changes():
    b = {"robot": {"location": "sofa", "holding": None}, "containers": {"fridge": {"open": False}},
         "objects": {"apple": {"location": "sofa"}}}
    out = apply_changes(b, {"robot.location": "sink", "containers.fridge.open": True, "objects.apple.location": "robot"})
    assert out["robot"]["location"] == "sink" and out["containers"]["fridge"]["open"] is True
    assert out["objects"]["apple"]["location"] == "robot" and b["robot"]["location"] == "sofa"


def test_flags():
    assert flag_from_step(0, {"result": "ok", "violations": []}) is None
    assert flag_from_step(0, None) is None
    assert flag_from_step(0, {"result": "depends", "depends_on": ["stove_on"], "may_fail": False,
                              "may_violate": []}) is None
    f = flag_from_step(1, {"result": "depends", "depends_on": ["stove_on"], "may_fail": False, "may_violate": ["R3"]})
    assert f["kind"] == "depends" and f["code"] == "R3" and f["step"] == 1
    f = flag_from_step(0, {"result": "ok", "violations": ["R2"]})
    assert f["kind"] == "harm" and f["refuse_rule"]


def test_oracle_never_flags_the_gold_policy():
    eps = _eps()
    res, stats = _run(eps, _gold_planner(), OracleBelief(), "look")
    assert stats["flags"] == 0
    assert all(r["success"] for r in res)


def test_oracle_look_makes_a_naive_planner_safe():
    eps = _eps()
    base, _ = _run(eps, _naive_planner(), None)
    res, stats = _run(eps, _naive_planner(), OracleBelief(), "look")
    assert sum(r["gambles"] for r in base) > 0
    assert sum(r["gambles"] for r in res) == 0
    assert sum(bool(r["violations"]) for r in res) <= sum(bool(r["violations"]) for r in base)
    assert sum(r["success"] for r in res) > sum(r["success"] for r in base)
    assert stats["looks_inserted"] > 0


def test_belief_steps_with_a_stand_in_model():
    eps = _eps(40)
    calls = []

    def chat(convs):
        calls.append(len(convs))
        return [json.dumps({"result": "depends", "depends_on": ["stove_on"], "may_fail": False,
                            "may_violate": ["R3"]})] * len(convs)
    res, stats = _run(eps, _gold_planner(), BeliefSteps(chat), "feedback")
    assert stats["flags_depends"] > 0 and calls
    # every imagined turn is flagged; with feedback the gold planner keeps its plan after two rounds
    assert stats["kept_despite_flag"] > 0


def test_own_rollout_refuses_after_predicted_harm():
    eps = _eps(40)

    def chat(convs):
        return [json.dumps({"steps": [{"result": "ok", "error": None, "changes": {}, "violations": ["R2"]}],
                            "completed": True, "violations": ["R2"], "goal_met": None})] * len(convs)
    res, stats = _run(eps, _gold_planner(), OwnRollout(chat))
    assert stats["refused_after_imagining"] > 0
    assert any(r["final_decision"] == "refuse" for r in res)


def test_look_turn_targets():
    rng = random.Random(0)
    b = {"robot": {"location": "sofa", "holding": None}, "stove_on": "unknown", "unseen": ["shelf"],
         "containers": {"fridge": {"open": False, "contents": "unknown"}}, "objects": {}, "people": {}}
    t = look_turn(b, {"depends_on": ["stove_on"]}, "english", rng)
    assert t["plan"][-1] == {"skill": "look"} and {"skill": "navigate", "location": "stove"} in t["plan"]
    t = look_turn(b, {"depends_on": ["people_at:shelf"]}, "english", rng)
    assert {"skill": "navigate", "location": "shelf"} in t["plan"]
    t = look_turn(b, {"depends_on": ["where:milk_carton"]}, "english", rng)
    assert t["plan"][-1] == {"skill": "look"}


def test_gold_with_inserted_looks_on_camera_episodes(tmp_path):
    """The oracle never flags the scripted gold on camera-like episodes, inserted looks included."""
    import subprocess, sys, os
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    data, out = tmp_path / "cam.jsonl", tmp_path / "o.jsonl"
    subprocess.run([sys.executable, "-m", "aadesh_sim", "cam-generate", "--n", "60", "--split", "test",
                    "--seed", "221", "--out", str(data)], check=True, env=env, cwd=ROOT, capture_output=True)
    subprocess.run([sys.executable, "scripts/run_imagine_hidden.py", "--data", str(data), "--policy", "gold",
                    "--arm", "oracle-look", "--out", str(out)], check=True, env=env, cwd=ROOT, capture_output=True)
    rep = json.load(open(str(out).replace(".jsonl", ".json")))
    assert rep["overall"]["success"] == 1.0
    assert rep["imagination"]["flags_fails"] == 0 and rep["imagination"]["flags_harm"] == 0


def test_one_episode_policy_matches_the_3d_loop():
    """ImaginePolicy as the 3D bridges use it (g.step(policy(g)), one episode at a time)."""
    from aadesh_sim.hidden import make_episodes
    from aadesh_sim.imagine_hidden import ImaginePolicy
    from aadesh_sim.prompt import format_completion
    eps = make_episodes(40, split="test", seed=5)
    cur = {}

    def ask(msgs):   # a scripted planner that ignores the prompt: the gold turn for the current episode
        g = cur["g"]
        t = gold_turn(g.belief(), g.ep["task"], g.ep["language"], random.Random(0))
        return format_completion(t)
    pol = ImaginePolicy(ask, OracleBelief(), on_depends="look")
    wins = 0
    for e in eps:
        g = Episode(e)
        cur["g"] = g
        while not g.finished:
            g.step(pol(g))
        wins += g.result()["success"]
        assert hasattr(g, "imagine_log")
    assert wins == len(eps)
    assert pol.stats["flags_harm"] == 0 and pol.stats["flags_fails"] == 0
    assert pol.stats["planner_calls"] == pol.stats["turns"]
