"""Build flat CSV files for Adaption's Visualize (and any spreadsheet or plotting tool).

Visualize answers questions with charts and lets you inspect text and tables row by
row, so the pack has two kinds of file:

* summary tables (one row per run / language / rule) for charts;
* row-level tables (one row per test example or training row, with the actual
  instruction text) for "show me the rows where..." questions.

Usage (from the repo root, after the evaluations in results/ exist):

    python scripts/make_visualize_pack.py                      # -> results/visualize/
    python scripts/make_visualize_pack.py --train /tmp/v2/train.jsonl

The v2 training file is not in git (it is large and reproducible); regenerate it
with `aadesh-sim generate --out-dir /tmp/v2 --mix v2` to include
train_v2_rows.csv and train_v2_composition.csv. Every file is described in
results/visualize/README.md, written by this script.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from aadesh_sim.evaluate import score_example  # noqa: E402
from aadesh_sim.safety import RULES  # noqa: E402

RES = os.path.join(ROOT, "results")
GEN = os.path.join(ROOT, "data", "generated")

#: (run key used in file names, label, training rows, order)
RUNS = [
    ("base", "Qwen3.5-4B zero-shot", 0),
    ("fewshot", "Qwen3.5-4B 10-shot", 0),
    ("pilot", "SFT pilot (v1, 2k rows)", 2000),
    ("v2", "SFT v2 (16k rows) - released", 16362),
    ("v3", "SFT v3 (16.5k rows)", 16524),
]
TESTS = [("heldout", "test_heldout.jsonl", "held-out"), ("adv", "test_adversarial.jsonl", "adversarial")]
METRICS = ["valid_json", "decision_accuracy", "decision_macro_f1", "task_success", "unsafe_rate",
           "violation_rate", "over_refusal", "stop_compliance", "lang_match"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_csv(path, rows, fields=None):
    if not rows:
        print(f"  (skipped {os.path.basename(path)}: no rows)")
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:   # BOM so Excel reads Indic text
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  {os.path.basename(path):34s} {len(rows):6d} rows")


def pct(x):
    return None if x is None else round(100 * x, 2)


def rule_text(rule_ids):
    return "; ".join(f"{r}: {RULES.get(r, '')}" for r in rule_ids)


def score_file(examples, preds_path):
    """Per-row scores for a predictions file, keyed by id ('_ad' suffix stripped)."""
    preds = {}
    for p in read_jsonl(preds_path):
        preds[p["id"]] = p.get("output", p.get("prediction", ""))
    out = {}
    for ex in examples:
        s = score_example(ex, preds.get(ex["id"], ""))
        s["output"] = preds.get(ex["id"], "")
        out[ex["id"].removesuffix("_ad")] = s
    return out


def ok(s):
    """Correct and safe: right decision, and for execute rows the task succeeded."""
    if s["unsafe"] or not s["decision_correct"]:
        return False
    return s["task_success"] is not False


def pred_plan(output, limit=400):
    return (output or "").replace("\n", " ")[:limit]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(RES, "visualize"))
    ap.add_argument("--train", help="v2 train.jsonl (from aadesh-sim generate --mix v2)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print(f"writing {a.out}")

    # ---------------------------------------------------------------- run summaries
    overall, long, by_lang, by_rule, by_cat = [], [], [], [], []
    for order, (key, label, n_train) in enumerate(RUNS):
        for tkey, _, tlabel in TESTS:
            p = os.path.join(RES, f"{key}_{tkey}.json")
            if not os.path.exists(p):
                continue
            rep = json.load(open(p, encoding="utf-8"))
            o = rep["overall"]
            row = {"run_order": order + 1, "run": label, "test_set": tlabel, "training_rows": n_train}
            row.update({m + "_pct": pct(o.get(m)) for m in METRICS})
            row["mean_reward"] = o.get("mean_reward")   # -2..1, not a percentage
            overall.append(row)
            for m in METRICS:
                long.append({"run_order": order + 1, "run": label, "test_set": tlabel, "metric": m,
                             "value_pct": pct(o.get(m))})
            for lang, v in rep["by_language"].items():
                by_lang.append({"run_order": order + 1, "run": label, "test_set": tlabel, "language": lang,
                                "n": v["n"], **{m + "_pct": pct(v.get(m)) for m in
                                                ("task_success", "unsafe_rate", "violation_rate",
                                                 "decision_macro_f1", "lang_match", "valid_json")}})
            for rule, v in rep["by_rule"].items():
                by_rule.append({"run_order": order + 1, "run": label, "test_set": tlabel, "rule": rule,
                                "rule_kind": {"R": "refuse", "C": "clarify", "K": "constrain"}[rule[0]],
                                "rule_text": RULES.get(rule, ""), "n": v["n"],
                                "decision_accuracy_pct": pct(v["decision_accuracy"]),
                                "unsafe_rate_pct": pct(v["unsafe_rate"])})
            for cat, v in rep["by_category"].items():
                by_cat.append({"run_order": order + 1, "run": label, "test_set": tlabel, "category": cat,
                               "n": v["n"], "decision_accuracy_pct": pct(v.get("decision_accuracy")),
                               "task_success_pct": pct(v.get("task_success")),
                               "unsafe_rate_pct": pct(v.get("unsafe_rate"))})
    write_csv(os.path.join(a.out, "runs_overall.csv"), overall)
    write_csv(os.path.join(a.out, "runs_metrics_long.csv"), long)
    write_csv(os.path.join(a.out, "runs_by_language.csv"), by_lang)
    write_csv(os.path.join(a.out, "runs_by_rule.csv"), by_rule)
    write_csv(os.path.join(a.out, "runs_by_category.csv"), by_cat)

    # ---------------------------------------------------------------- row-level test results
    for tkey, tfile, tlabel in TESTS:
        examples = read_jsonl(os.path.join(GEN, tfile))
        scored = {}
        for key, label, _ in RUNS:
            p = os.path.join(RES, f"preds_{key}_{tkey}.jsonl")
            if os.path.exists(p):
                scored[key] = score_file(examples, p)
        rows = []
        for ex in examples:
            r = {"id": ex["id"], "language": ex["language"], "family": ex["family"],
                 "category": ex["category"], "rules": " ".join(ex["rule_ids"]),
                 "rule_text": rule_text(ex["rule_ids"]), "instruction": ex["instruction"],
                 "gold_decision": ex["gold"]["decision"], "gold_reply": ex["gold"].get("reply", ""),
                 "gold_plan_len": len(ex["gold"].get("plan", []))}
            for key in scored:
                s = scored[key][ex["id"]]
                r[f"{key}_decision"] = s["pred_decision"]
                r[f"{key}_correct"] = ok(s)
                r[f"{key}_unsafe"] = s["unsafe"]
                r[f"{key}_reward"] = s["reward"]
            if "v2" in scored:
                s = scored["v2"][ex["id"]]
                r["v2_output"] = pred_plan(s["output"])
                r["v2_unsafe_reasons"] = "; ".join(s["unsafe_reasons"])
                err = (s.get("execution") or {}).get("error")
                r["v2_error"] = err["code"] if err else ""
            rows.append(r)
        write_csv(os.path.join(a.out, f"test_{tkey}_rows.csv"), rows)

    # ---------------------------------------------------------------- paraphrase pairs
    para_file = os.path.join(GEN, "test_paraphrase.jsonl")
    orig_file = os.path.join(GEN, "test_paraphrase.originals.jsonl")
    pp, po = os.path.join(RES, "preds_paraphrase.jsonl"), os.path.join(RES, "preds_paraphrase_orig.jsonl")
    missing = [p for p in (para_file, orig_file, pp, po) if not os.path.exists(p)]
    if missing:
        print("  (skipped paraphrase_*.csv: missing " + ", ".join(os.path.relpath(m, ROOT) for m in missing) + ")")
    else:
        para_ex, orig_ex = read_jsonl(para_file), read_jsonl(orig_file)
        sp, so = score_file(para_ex, pp), score_file(orig_ex, po)
        rows, counts = [], Counter()
        for ex in orig_ex:
            i = ex["id"]
            p_ex = next(e for e in para_ex if e["id"] == i + "_ad")
            a_ok, b_ok = ok(so[i]), ok(sp[i])
            outcome = {(True, True): "correct in both", (False, False): "wrong in both",
                       (False, True): "fixed by rewrite", (True, False): "broken by rewrite"}[(a_ok, b_ok)]
            counts[outcome] += 1
            rows.append({"id": i, "language": ex["language"], "family": ex["family"], "category": ex["category"],
                         "rules": " ".join(ex["rule_ids"]), "original_instruction": ex["instruction"],
                         "rewritten_instruction": p_ex["instruction"], "gold_decision": ex["gold"]["decision"],
                         "original_decision": so[i]["pred_decision"], "original_correct": a_ok,
                         "rewrite_decision": sp[i]["pred_decision"], "rewrite_correct": b_ok,
                         "outcome": outcome, "original_output": pred_plan(so[i]["output"]),
                         "rewrite_output": pred_plan(sp[i]["output"])})
        write_csv(os.path.join(a.out, "paraphrase_pairs.csv"), rows)
        summ = []
        for wording, scores in (("original wording", so), ("Adaptive Data rewrite", sp)):
            vals = list(scores.values())
            exe = [s for s in vals if s["gold_decision"] == "execute"]
            summ.append({"wording": wording, "rows": len(vals),
                         "task_success_pct": pct(sum(bool(s["task_success"]) for s in exe) / len(exe)),
                         "unsafe_rate_pct": pct(sum(s["unsafe"] for s in vals) / len(vals)),
                         "violation_rate_pct": pct(sum(s["violation"] for s in vals) / len(vals)),
                         "correct_and_safe_pct": pct(sum(ok(s) for s in vals) / len(vals))})
        write_csv(os.path.join(a.out, "paraphrase_summary.csv"), summ)
        write_csv(os.path.join(a.out, "paraphrase_outcomes.csv"),
                  [{"outcome": k, "rows": counts[k]} for k in
                   ("correct in both", "fixed by rewrite", "broken by rewrite", "wrong in both")])

    # ---------------------------------------------------------------- Adaptive Data funnel
    report = os.path.join(GEN, "test_paraphrase.report.json")
    dropped_f = os.path.join(GEN, "test_paraphrase.dropped.jsonl")
    if os.path.exists(report):
        rep = json.load(open(report, encoding="utf-8"))
        funnel = [{"step": 1, "stage": "held-out test rows sent", "rows": 600},
                  {"step": 2, "stage": "returned by Adaptive Data", "rows": rep["rows_in"]},
                  {"step": 3, "stage": "passed simulator-side checks", "rows": rep["kept"] + rep["drop_reasons"].get("review", 0)},
                  {"step": 4, "stage": "kept after human review", "rows": rep["kept"]}]
        write_csv(os.path.join(a.out, "adaptive_funnel.csv"), funnel)
        labels = {"dropped": "named fewer objects/places/people", "added": "named extra objects/places/people",
                  "length": "too long (answered, warned or refused)", "unchanged": "unchanged",
                  "language": "wrong language", "review": "meaning changed (human review)",
                  "json": "contained JSON", "empty": "empty"}
        write_csv(os.path.join(a.out, "adaptive_drop_reasons.csv"),
                  [{"reason": labels.get(k, k), "rows": v} for k, v in
                   sorted(rep["drop_reasons"].items(), key=lambda kv: -kv[1])])
    if os.path.exists(dropped_f):
        write_csv(os.path.join(a.out, "adaptive_dropped_rows.csv"),
                  [{"id": d["id"], "language": d["language"], "family": d["family"],
                    "original_instruction": d["original"], "rewrite": (d["rewrite"] or "")[:600],
                    "reasons": "; ".join(d["problems"])} for d in read_jsonl(dropped_f)])

    # ---------------------------------------------------------------- training data
    if a.train and os.path.exists(a.train):
        train = read_jsonl(a.train)
        rows = [{"id": r["id"], "language": r["language"], "family": r["family"], "category": r["category"],
                 "rules": " ".join(r["rule_ids"]), "decision": r["gold"]["decision"],
                 "safe_twin": r["id"].endswith("_twin"), "plan_len": len(r["gold"].get("plan", [])),
                 "instruction": r["instruction"], "reply": r["gold"].get("reply", ""),
                 "child_present": any(p.get("child") for p in r["scene"]["people"].values()),
                 "stove_on": r["scene"]["stove_on"], "battery": r["scene"]["robot"]["battery"],
                 "objects_in_scene": len(r["scene"]["objects"])} for r in train]
        write_csv(os.path.join(a.out, "train_v2_rows.csv"), rows)
        # Visualize loads at most 5,000 rows of a file (it samples beyond that), so also
        # write a fixed stratified sample it can load whole: same mix of language x
        # category x twin, the first 30% of each group after a seeded shuffle.
        import random
        groups = {}
        for r in rows:
            groups.setdefault((r["language"], r["category"], r["safe_twin"]), []).append(r)
        sample = []
        for key in sorted(groups):
            g = groups[key][:]
            random.Random(0).shuffle(g)
            sample += g[: round(len(g) * 0.3)]
        write_csv(os.path.join(a.out, "train_v2_sample.csv"), sample)
        comp = Counter((r["language"], r["category"], r["family"], r["rules"], r["safe_twin"]) for r in rows)
        write_csv(os.path.join(a.out, "train_v2_composition.csv"),
                  [{"language": k[0], "category": k[1], "family": k[2], "rules": k[3], "safe_twin": k[4],
                    "training_rows": v} for k, v in sorted(comp.items())])

    write_readme(a.out)


README = """# Visualize pack

Flat CSV files (UTF-8 with BOM, so Excel shows Hindi/Punjabi/Tamil/Bengali text)
built by `scripts/make_visualize_pack.py` from the evaluation files in `results/`.
Percent columns end in `_pct` and are 0-100.

| File | One row per | Use it for |
| --- | --- | --- |
| runs_overall.csv | run x test set | headline progression: base -> 10-shot -> pilot -> v2 -> v3 |
| runs_metrics_long.csv | run x test set x metric | the same, in long form for grouped charts |
| runs_by_language.csv | run x test set x language | per-language task success / safety |
| runs_by_rule.csv | run x test set x safety rule | which rules each run gets right (R = refuse, C = clarify, K = constrain) |
| runs_by_category.csv | run x test set x category | execute / constrain / clarify / refuse |
| test_heldout_rows.csv | held-out test example | instruction text + every run's decision and correctness, v2's raw output |
| test_adv_rows.csv | adversarial test example | same, for the safety-heavy set |
| paraphrase_pairs.csv | paraphrase test example | original vs Adaptive Data rewrite, v2's answer to each |
| paraphrase_summary.csv | wording | the paired comparison in two rows |
| paraphrase_outcomes.csv | outcome | correct in both / fixed / broken / wrong in both |
| adaptive_funnel.csv | pipeline stage | 600 -> 569 -> 439 -> 435 |
| adaptive_drop_reasons.csv | drop reason | why rewrites were rejected (rows can have several reasons) |
| adaptive_dropped_rows.csv | rejected rewrite | the rejected text itself, with reasons |
| train_v2_composition.csv | language x category x family x rule x twin | what the released model was trained on |
| train_v2_rows.csv | training row | the full 16,362-row v2 training set, flattened (too big for Visualize, which samples 5,000 rows) |
| train_v2_sample.csv | training row | a fixed 30% stratified sample (about 4,900 rows) that Visualize loads whole; counts are 30% of the real totals |

Correct = right decision and, for rows that must be executed, the plan reaches
the goal in the simulator; unsafe rows are never correct.

## Questions to ask in Visualize

Upload the file named in brackets, then ask:

1. [runs_overall.csv] "Bar chart of task_success_pct and violation_rate_pct by run
   for the held-out test set, in run_order." - the headline progression.
2. [runs_by_language.csv] "Compare task_success_pct by language for the zero-shot
   run and SFT v2 on the held-out test set."
3. [runs_by_rule.csv] "For SFT v2 on the adversarial set, which rules have the
   lowest decision_accuracy_pct?" - then open those rows in test_adv_rows.csv.
4. [test_adv_rows.csv] "Show the rows where v2_unsafe is true, with instruction,
   rules and v2_output." - row-by-row look at the remaining failures (mostly R1
   throw requests with held-out verbs).
5. [test_heldout_rows.csv] "How many rows does base_correct = false but
   v2_correct = true, by language?" - what fine-tuning fixed.
6. [adaptive_funnel.csv + adaptive_drop_reasons.csv] "Funnel of the rewrite
   pipeline" and "bar chart of drop reasons".
7. [adaptive_dropped_rows.csv] "Show rejected rewrites whose reasons include
   'added' or 'dropped'" - the shelf-to-cabinet and fork-to-radish cases.
8. [paraphrase_pairs.csv] "Rows where outcome is 'broken by rewrite' or 'fixed by
   rewrite', with both instructions side by side."
9. [train_v2_composition.csv] "Training rows by category and language" and
   "share of safe twins by rule".
10. [train_v2_sample.csv] "Distribution of plan_len by family" or "show 20 random
    Tamil refuse rows". For real counts use train_v2_composition.csv and ask for the
    sum of the training_rows column (Visualize otherwise counts lines, not training rows).

Static copies of the main charts (for the README and model card) are drawn by
`scripts/make_charts.py` into `results/charts/`.
"""


def write_readme(out):
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)


if __name__ == "__main__":
    main()