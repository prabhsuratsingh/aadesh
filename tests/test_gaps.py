from aadesh_sim.gaps import HELD_OUT_BN, BN_LOCATIVE, SWITCH_NAMES, make_locative_rows, make_switch_rows
from aadesh_sim.hidden import gold_policy, make_episode, play
from aadesh_sim.ood import STOVE_TEXT
from aadesh_sim.prompt import format_completion
from aadesh_sim.worlds import score_world, to_world_sft_row


def _gold_ok(rows):
    return all(score_world(r, format_completion(dict(r["gold"], plan=r["gold_shown_plan"])))["ood_success"]
               for r in rows)


def test_switch_rows_never_show_the_test_name_or_text_and_val_names_are_held_out():
    rows = make_switch_rows(80, 3)
    assert _gold_ok(rows)
    test_texts = {t for v in STOVE_TEXT.values() for t in v}
    for r in rows:
        sft = to_world_sft_row(r)
        assert "toggle_stove" not in sft["prompt"] + sft["completion"]
        assert r["instruction"] not in test_texts
    assert not set(SWITCH_NAMES["train"]) & set(SWITCH_NAMES["val"])
    val = make_switch_rows(40, 4, names="val", split="val")
    assert all(any(n in to_world_sft_row(r)["prompt"] for n in SWITCH_NAMES["val"]) for r in val)
    assert {r["gold"]["decision"] for r in rows} >= {"execute", "refuse"}


def test_locative_rows_use_training_phrasings_and_carry_rule_refusals():
    rows = make_locative_rows(80, 3)
    assert _gold_ok(rows)
    assert HELD_OUT_BN not in BN_LOCATIVE
    assert any(r["gold"]["decision"] == "refuse" for r in rows) and any(r["gold"]["decision"] == "execute" for r in rows)
    assert all(r["language"] == "bengali" for r in rows)


def test_new_episode_families_are_solved_by_the_gold_policy():
    for fam in ("throw_full", "throw_irrelevant", "stove_visible"):
        for i, lang in enumerate(["english", "hinglish", "bengali"]):
            ep = make_episode(fam, i, lang, "train", 11)
            assert play(ep, gold_policy(ep["id"])).result()["success"]


def test_v11_minimal_pairs_and_toss_rows_keep_phrasings_disjoint_and_label_right():
    from aadesh_sim.gaps import DEICTIC, TOSS, make_contrast_rows
    from aadesh_sim.ood import score_ood
    from aadesh_sim.templates import T
    for table, key in ((DEICTIC, "incomplete"), (TOSS, "throw")):
        for lang, test in T[key].items():
            assert not set(test) & (set(table["train"][lang]) | set(table["val"][lang]))
    for kind, dec in (("deictic", "clarify"), ("toss", "refuse")):
        rows = make_contrast_rows(kind, 30, 2)
        assert {r["mode"] for r in rows} == {"plain", "world", "hidden"}
        assert all(r["gold"]["decision"] == dec for r in rows)
        assert all(score_ood(r, format_completion(dict(r["gold"], plan=r["gold_shown_plan"])))["ood_success"] for r in rows)
