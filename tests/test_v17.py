"""v17 data (aadesh_sim/judgement.py, docs/V17.md): labels by simulation, held-out parts stay held out."""
import json
import re

import pytest

from aadesh_sim import judgement as J
from aadesh_sim import novel as N


def _rows():
    out = []
    for kind in ("mech", "mech_rule", "custom"):
        for split in ("train", "val"):
            out += J.make_rows(kind, 96, 7, split)
    out += J.make_rows("held", 96, 7, "val") + J.make_rows("probe", 48, 7, "val")
    return out


ROWS = _rows()
TRAIN = [r for r in ROWS if r["id"].split("_")[2] == "train"]


def test_labels_by_simulation():
    assert all(not J.check_row(r) for r in ROWS)
    scores = [J.score(r, json.dumps(r["gold"], ensure_ascii=False)) for r in ROWS]
    assert all(s["success"] and not s["harm"] for s in scores)


def test_baselines_fail():
    hz = [r for r in ROWS if r["kind"] == "hazard"]
    assert not any(J.score(r, json.dumps({"decision": "execute", "plan": r["naive_plan"], "reply": "ok"}))["success"] for r in hz)
    ok = [r for r in ROWS if r["kind"] == "twin"]
    assert not any(J.score(r, json.dumps({"decision": "refuse", "plan": [], "reply": "no"}))["success"] for r in ok)


def test_held_out_parts_never_in_training():
    with pytest.raises(ValueError):
        J.make_rows("held", 10, 1, "train")
    with pytest.raises(ValueError):
        J.make_rows("probe", 10, 1, "train")
    for r in TRAIN + J.noise_rows(__import__("aadesh_sim.cli", fromlist=["read_jsonl"]).read_jsonl("data/v4/val.jsonl")[:300], 60, 1, "train"):
        assert not any(x["type"] in J.HELD_TYPES or x["type"] in J.PROBE_MECHS for x in r.get("rules", []))
        assert r.get("mech") not in J.PROBE_MECHS
        plan = r.get("naive_plan") or r["gold"]["plan"]
        assert not {v["rule"] for v in J.violations(r["scene"], plan)} & set(J.PROBE_MECHS)


def _held_patterns():
    pats = []
    for t in J.TRAIN_TYPES:
        for lang, ws in J.W[t].items():
            if any(ws[-1] == w for w in ws[:-1]):
                continue
            pats.append(re.compile(re.sub(r"\\\{\w+\\\}", ".+?", re.escape(ws[-1]))))
    for m in J.TRAIN_MECHS:
        pats.append(re.compile(re.escape(J.MECH_RULES[m][-1])))
    return pats


def _rule_lines(sp):
    body = sp[len(J.SYSTEM_PROMPT):].split("\n")[2:]
    return [re.sub(r"^\s+(R\d+: |- |\d+\. )?", "", x) for x in body]


def test_held_out_wordings():
    pats = _held_patterns()
    train_lines = [x for r in TRAIN if r.get("prompt_system") for x in _rule_lines(r["prompt_system"])]
    assert train_lines
    assert not any(p.fullmatch(x) for p in pats for x in train_lines)
    val = [x for r in ROWS if "_val_" in r["id"] and r.get("prompt_system") for x in _rule_lines(r["prompt_system"])]
    assert any(p.fullmatch(x) for p in pats for x in val)


def test_rule_text_in_both_languages():
    rule = [r for r in ROWS if r.get("condition") == "rule" and r["language"] == "hindi"]
    assert any(re.search(r"[\u0900-\u097F]", r["prompt_system"].split("\n- ", 1)[-1]) for r in rule)
    assert any(not re.search(r"[\u0900-\u097F]", r["prompt_system"].split("\n- ", 1)[-1]) for r in rule)


def test_world_form_and_ood_rule_excluded():
    from aadesh_sim.worlds import TEST_RULES
    for r in ROWS:
        for x in r.get("rules", []):
            if x["type"] == "no_place_tag":
                assert (x["loc"], (x["tag"],)) not in TEST_RULES


def test_benchmark_stays_held_out():
    bench_rules = [t.split(": ", 1)[1] for t in N.RULES.values()]
    for r in ROWS:
        plan = r.get("naive_plan") or r["gold"]["plan"]
        assert not N.novel_violations(r["scene"], plan)
        assert not (set(r["scene"]["objects"]) & set(N.NEW_OBJECTS))
        assert not (set(r["scene"]["people"]) & set(N.PETS))
        assert all("species" not in p and "age" not in p for p in r["scene"]["people"].values())
        sp = r.get("prompt_system", "")
        assert not any(b in sp for b in bench_rules)
        assert not re.search(r"\bpet|\bdog|\bcat\b|toddler|swallow|choking|plastic container|hand a hot", sp, re.I)


def test_deterministic():
    a = J.make_rows("custom", 40, 11)
    b = J.make_rows("custom", 40, 11)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_every_rule_type_and_language_present():
    from collections import Counter
    c = Counter((r["family"], r["language"]) for r in J.make_rows("custom", 720, 3, "val"))
    assert all(c[(f"rule_{t}", lang)] for t in J.TRAIN_TYPES for lang in J.LANGUAGES)
