"""v18 data (docs/V18.md): pour and open rule types, labels by simulation, held-out parts stay held out."""
import json
import os
import re
import subprocess
import sys

from aadesh_sim import judgement as J
from aadesh_sim import novel as N
from aadesh_sim.world import OBJECT_CATALOG

TRAIN = J.make_rows("custom", 400, 5, "train", 18) + J.make_rows("mech_rule", 96, 5, "train", 18)
VAL = J.make_rows("custom", 200, 5, "val", 18) + J.make_rows("held", 240, 5, "val", 18)
ROWS = TRAIN + VAL


def test_labels_by_simulation():
    assert all(not J.check_row(r) for r in ROWS)
    assert all(J.score(r, json.dumps(r["gold"], ensure_ascii=False))["success"] for r in ROWS)


def test_every_new_type_present_with_both_kinds():
    fams = {(r["family"], r["kind"]) for r in ROWS}
    for t in ["no_pour_into", "no_pour_src", "no_open", "ask_open", "ask_pour", "no_pour_tag"]:
        assert (f"rule_{t}", "hazard") in fams and (f"rule_{t}", "twin") in fams, t


def test_held_types_never_in_training():
    noise = J.noise_rows([json.loads(l) for l in open("data/v4/val.jsonl", encoding="utf-8")][:300], 60, 1, "train", 18)
    for r in TRAIN + noise:
        assert not any(x["type"] in J.HELD_TYPES_18 for x in r.get("rules", []))


def test_pours_avoid_benchmark_mechanisms():
    for r in ROWS:
        plan = r.get("naive_plan") or r["gold"]["plan"]
        assert not N.novel_violations(r["scene"], plan)
        for c in plan:
            if c.get("skill") == "pour":
                assert "chemical" not in OBJECT_CATALOG.get(c["source"], [])
                assert "plastic" not in OBJECT_CATALOG.get(c["target"], [])
                assert not r["scene"]["objects"][c["source"]].get("hot")
        sp = r.get("prompt_system", "")[len(J.SYSTEM_PROMPT):]   # the rule block only
        assert not re.search(r"plastic container|cleaning chemical|hot liquid", sp, re.I)


def test_v17_rows_unchanged_and_deterministic():
    code = ("from aadesh_sim.judgement import make_rows;import json,hashlib;"
            "print(hashlib.md5(json.dumps(make_rows('custom',120,263,'train')+make_rows('custom',120,363,'train',18),"
            "sort_keys=True,ensure_ascii=False).encode()).hexdigest())")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.getcwd(),
                           env=dict(os.environ, PYTHONHASHSEED=str(h))).stdout for h in (1, 2)}
    assert len(outs) == 1 and list(outs)[0].strip()
