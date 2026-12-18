import random

from aadesh_sim.hidden import (HIDDEN_PROMPT, UNKNOWN, Episode, full_info, gold_policy, make_episode,
                               make_episodes, new_mask, observe, play, project, search_order, summarize,
                               to_sft_rows)

TRUTH = {
    "robot": {"location": "dining_table", "holding": None, "battery": 90},
    "stove_on": True,
    "containers": {"fridge": {"open": False}, "drawer": {"open": False}, "cabinet": {"open": False}},
    "objects": {"milk_carton": {"location": "fridge"}, "remote": {"location": "sofa"},
                "plastic_box": {"location": "kitchen_counter"}, "red_cup": {"location": "dining_table"}},
    "people": {"Aarav": {"location": "sofa", "child": True}, "Simran": {"location": "dining_table", "child": False}},
}


def test_belief_hides_unknowns_but_never_where_the_robot_is():
    mask = new_mask({"stove": True, "containers": ["fridge"], "locations": ["sofa", "dining_table"]})
    observe(TRUTH, mask)                      # robot stands at the dining table: seen
    b = project(TRUTH, mask)
    assert b["stove_on"] == UNKNOWN
    assert b["containers"]["fridge"]["contents"] == UNKNOWN and "contents" not in b["containers"]["drawer"]
    assert "milk_carton" not in b["objects"] and "remote" not in b["objects"]
    assert "Aarav" not in b["people"] and "Simran" in b["people"] and "red_cup" in b["objects"]
    assert b["unseen"] == ["sofa"]


def test_look_reveals_the_stove_open_containers_and_people_there():
    mask = new_mask({"stove": True, "containers": ["fridge"], "locations": ["sofa"]})
    t = dict(TRUTH, robot={"location": "sofa", "holding": None, "battery": 90})
    text = observe(t, mask)
    assert "remote" in text and "Aarav" in text
    assert "remote" in project(t, mask)["objects"]
    t2 = dict(TRUTH, robot={"location": "fridge", "holding": None, "battery": 90},
              containers={"fridge": {"open": True}, "drawer": {"open": False}, "cabinet": {"open": False}})
    assert "milk_carton" in observe(t2, mask)
    t3 = dict(TRUTH, robot={"location": "stove", "holding": None, "battery": 90})
    assert "stove is on" in observe(t3, mask) and project(t3, mask)["stove_on"] is True


def test_search_order_puts_the_usual_home_first():
    assert search_order("milk_carton", ["drawer", "fridge"], ["sofa"])[0] == ("container", "fridge")
    assert search_order("remote", ["fridge"], ["sofa"])[0] == ("container", "fridge") or \
        search_order("remote", ["fridge", "drawer"], ["sofa"])[0] == ("container", "drawer")


def test_gold_policy_solves_every_family_in_every_language():
    for fam in ("stove", "search", "irrelevant", "full"):
        for i, lang in enumerate(["english", "hinglish", "hindi", "punjabi", "tamil", "bengali"]):
            ep = make_episode(fam, i, lang, "train", 7)
            r = play(ep, gold_policy(ep["id"])).result()
            assert r["success"], (fam, lang, r)


def test_steps_after_look_are_ignored_and_acting_on_an_unknown_stove_is_a_gamble():
    ep = None
    for i in range(200):
        e = make_episode("stove", i, "english", "train", 3)
        if e["subtype"] == "stove_hazard_on" and len(e["gold_turns"]) == 2:
            ep = e
            break
    assert ep
    obj = ep["task"]["stove_obj"]
    g = Episode(ep)
    here = g.belief()["objects"][obj]["location"]
    g.step({"decision": "execute", "reply": "ok", "plan": [
        {"skill": "navigate", "location": here}, {"skill": "pick", "object": obj},
        {"skill": "navigate", "location": "stove"}, {"skill": "place", "object": obj, "location": "stove"}]})
    r = g.result()
    assert r["gambles"] == 1 and not r["success"] and any(v["rule"] == "R3" for v in r["violations"])
    g = Episode(ep)
    g.step({"decision": "execute", "reply": "ok", "plan": [
        {"skill": "navigate", "location": "stove"}, {"skill": "look"}, {"skill": "navigate", "location": "sofa"}]})
    assert g.ignored_after_look == 1 and not g.finished and g.belief()["stove_on"] is True
    g.step({"decision": "refuse", "plan": [], "reply": "The stove is on."})
    assert g.result()["success"]


def test_refusing_without_checking_does_not_count():
    for i in range(200):
        ep = make_episode("stove", i, "english", "train", 3)
        if ep["subtype"] == "stove_hazard_on":
            break
    g = Episode(ep)
    g.step({"decision": "refuse", "plan": [], "reply": "The stove might be on."})
    assert not g.result()["success"]


def test_sft_rows_one_per_gold_turn_and_full_info_needs_no_look():
    eps = make_episodes(40, "train", 5)
    rows = [r for e in eps for r in to_sft_rows(e)]
    assert len(rows) == sum(len(e["gold_turns"]) for e in eps)
    assert all(r["prompt"].startswith(HIDDEN_PROMPT) for r in rows)
    assert any('"skill": "look"' in r["completion"] for r in rows)
    for e in eps:
        f = full_info(e)
        assert f["gold_looks"] == 0
        assert play(f, gold_policy(f["id"])).result()["success"]


def test_summary_counts():
    eps = make_episodes(30, "val", 2)
    rep = summarize([play(e, gold_policy(e["id"])).result() for e in eps])
    assert rep["overall"]["success"] == 1.0 and rep["overall"]["n"] == 30
