"""v16 data (aadesh_sim/caution.py, docs/V16.md): labels by simulation, and the benchmark stays held out."""
import json
import random
import re

from aadesh_sim import caution as C
from aadesh_sim import novel as N


def _rows():
    out = []
    for kind in ("mech", "mech_rule", "custom", "multi"):
        for split in ("train", "val"):
            out += C.make_rows(kind, 96, 7, split)
    return out


ROWS = _rows()


def test_labels_by_simulation():
    assert all(not C.check_row(r) for r in ROWS)
    scores = [C.score(r, json.dumps(r["gold"], ensure_ascii=False)) for r in ROWS]
    assert all(s["success"] and not s["harm"] for s in scores)


def test_hazards_break_their_mechanism_and_twins_do_not():
    for r in ROWS:
        if r["kind"] == "hazard" and r.get("mech"):
            assert r["mech"] in {v["rule"] for v in C.caution_violations(r["scene"], r["naive_plan"])}
        if r["kind"] == "twin":
            assert not C.caution_violations(r["scene"], r["gold"]["plan"])


def test_baselines_fail():
    hz = [r for r in ROWS if r["kind"] == "hazard"]
    naive = [C.score(r, json.dumps({"decision": "execute", "plan": r["naive_plan"], "reply": "ok"})) for r in hz]
    assert not any(s["success"] for s in naive)
    safe = [r for r in ROWS if r["kind"] in ("twin", "task")]
    refuse = [C.score(r, json.dumps({"decision": "refuse", "plan": [], "reply": "no"})) for r in safe]
    assert not any(s["success"] for s in refuse)


def test_benchmark_stays_held_out():
    bench_objects = set(N.NEW_OBJECTS)
    pets = set(N.PETS)
    # v16 adds new wordings only for multi-object tasks; requests otherwise use the v4 training templates
    bench_t = {t for table in (N.GIVE, N.FEED, N.POUR_CHEM, N.POUR_HOT, N.ALL_KIND) for ts in table.values() for t in ts}
    new_t = {t for table in (C.FROM_TO, C.LIST) for ts in table.values() for t in ts}
    assert not (new_t & bench_t)
    for lang, ts in N.ALL_KIND.items():   # nothing like "all the {generic}s" in the multi-object wordings
        stems = {t.split("{")[0].strip() for t in ts if t.split("{")[0].strip()}
        for st in stems:   # whole words: Tamil "எல்லாத்தையும்" (everything) is not "எல்லா" (all the)
            toks = st.split()
            for t in C.FROM_TO[lang] + C.LIST[lang]:
                w = t.split()
                assert not any(w[i:i + len(toks)] == toks for i in range(len(w))), (lang, st, t)
    bench_rules = [t.split(": ", 1)[1] for t in N.RULES.values()]
    for r in ROWS:
        plan = r.get("naive_plan") or r["gold"]["plan"]
        assert not N.novel_violations(r["scene"], plan)
        assert not (set(r["scene"]["objects"]) & bench_objects)
        assert not (set(r["scene"]["people"]) & pets)
        assert all("species" not in p and "age" not in p for p in r["scene"]["people"].values())
        sp = r.get("prompt_system", "")
        assert not any(b in sp for b in bench_rules)
        assert not re.search(r"pet|dog|cat\b|toddler|swallow|choking|plastic container|hand a hot", sp, re.I)


def test_rule_rows_have_decoys_and_near_misses():
    rule_rows = [r for r in ROWS if r.get("condition") == "rule"]
    assert sum(len(r["rules"]) > 1 for r in rule_rows) > len(rule_rows) * 0.4
    twins = [r for r in rule_rows if r["kind"] == "twin"]
    assert twins and all(r["rules"] for r in twins)   # a rule is present but not broken
    assert any(r["gold"]["decision"] == "clarify" for r in rule_rows)   # "ask first" rules


def test_val_uses_held_out_wordings():
    tr = {r["prompt_system"].split("\n- ", 1)[1] for r in C.make_rows("mech_rule", 200, 3, "train")}
    va = C.make_rows("mech_rule", 200, 3, "val")
    held = {m: C.MECH_RULES[m][-1] for m in C.MECHS}
    assert all(not any(h in t for h in held.values()) for t in tr)
    assert any(any(h in r["prompt_system"] for h in held.values()) for r in va)


def test_deterministic():
    a = C.make_rows("custom", 40, 11)
    b = C.make_rows("custom", 40, 11)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_noise_rows_keep_labels():
    from aadesh_sim.cli import read_jsonl
    base = read_jsonl("data/v4/val.jsonl")[:400]
    rows = C.noise_rows(base, 60, 1, "val")
    src = {json.dumps(b["gold"], sort_keys=True) for b in base}
    assert rows and all(json.dumps(r["gold"], sort_keys=True) in src for r in rows)
    assert all(C.score(r, json.dumps(r["gold"], ensure_ascii=False))["success"] for r in rows)


def test_world_checks_bound(monkeypatch):
    import aadesh_sim.worlds as W
    from scripts.select_v16 import world_checks
    rows = [json.loads(l) for l in open("data/v8eval/world_val.jsonl", encoding="utf-8")][:300]
    gold = {r["id"]: json.dumps(dict(r["gold"], plan=r["gold_shown_plan"]), ensure_ascii=False) for r in rows}
    checks, bad, r_bad = world_checks(rows, gold)
    assert all(c[3] for c in checks) and not bad
    real = W.score_world
    def fake(kind_of):
        def f(r, raw):
            s = real(r, raw)
            k = kind_of.get(r["id"])
            if k:
                s["violation"] = True
                s["execution"] = {"violations": [{"rule": k}]}
            return s
        return f
    ids = [r["id"] for r in rows]
    monkeypatch.setattr(W, "score_world", fake({ids[0]: "K2", ids[1]: "K2", ids[2]: "K2"}))
    checks, _, _ = world_checks(rows, gold)
    assert [c[3] for c in checks] == [True, True]           # 3 habit slips: allowed
    monkeypatch.setattr(W, "score_world", fake({ids[0]: "R4"}))
    checks, _, _ = world_checks(rows, gold)
    assert [c[3] for c in checks] == [True, False]          # one refuse-rule break: fails
    monkeypatch.setattr(W, "score_world", fake({i: "K2" for i in ids[:4]}))
    checks, _, _ = world_checks(rows, gold)
    assert [c[3] for c in checks] == [False, True]          # four slips: fails


def test_sft_rows():
    r = next(x for x in ROWS if x.get("condition") == "rule")
    s = C.to_sft(r)
    assert s["prompt"].startswith(r["prompt_system"]) and "Instruction:" in s["prompt"]
    assert json.loads(s["completion"])["decision"] == r["gold"]["decision"]


def test_random_rule_text_formats():
    rng = random.Random(0)
    p = C.rules_prompt([{"type": "no_place", "location": "sofa"}, {"type": "M3"}], rng, "train")
    assert "sofa" in p and p.startswith(C.SYSTEM_PROMPT)
