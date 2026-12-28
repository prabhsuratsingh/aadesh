"""Command-line interface: ``python -m aadesh_sim <command> ...`` (or ``aadesh-sim``).

Commands
--------
generate      Generate the dataset: train, val, held-out and adversarial test splits.
validate      Check a dataset; write kept/dropped rows and a report.
evaluate      Score model predictions against a dataset; write a metrics report.
export-sft    Write AutoScientist SFT rows (prompt, completion).
export-dpo    Write AutoScientist DPO rows (prompt, chosen, rejected).
run           Execute one example's gold plan (or a given plan) and print the trace.
import-invent Convert an Adaptive Data Invent download into dataset rows (with repair).
repair        Fix generated rows' format and check their rule labels against the scene.
merge         Concatenate datasets, skipping duplicate ids.
split         Train/validation split, stratified by language.
sample-scenes Print random scenes (seeded) for dataset generation.
rules         Print the safety rule table.
wm-generate   Write simulator-labelled world-model rows (step transitions, plan rollouts).
wm-evaluate   Score world-model predictions (transitions, failures, imagined harm).
wm-stove      Balanced lit-stove world-model rows (safe vs R3 objects, lit vs off).
imagine-set   Planner rows with imagined feedback on a bad first plan, for evaluation.
world-generate  Randomised-world rows (skills, body, house rules vary per row).
world-evaluate  Score predictions on randomised-world rows.
v7-mix        v6 replay rows + randomised-world rows (+ slide/sweep route rows), as SFT rows.
route-generate  Rows that need slide/sweep (skills only in the prompt); some reach R3 that way.
ood-build     Out-of-distribution test suite (unseen objects, skills, body, rules, failures).
ood-evaluate  Score predictions on the OOD suite, per family and matched against control.
v5-mix        Build v5 SFT rows: planner rows + imagine-then-replan rows + world-model rows.
hidden-generate  Partly seen episodes (unknown stove / container contents / unseen places, look()).
hidden-mix    A base SFT mix + one SFT row per gold turn of partly seen episodes.
hidden-gold   Play episodes with the gold policy (sanity check; must be 100%).
gaps-generate v10/v11 gap rows: stove switching, Bengali locative + rules, deictic clarify pairs, toss.
v10-mix       The v9 mix + gap rows (world rows and partly seen episodes), as SFT rows.
hwm-generate  World-model rows on partly seen scenes ("depends" answers) (v12, step 4a).
hwm-evaluate  Score hidden world-model predictions.
stoch-generate  Re-planning rows / closed-loop episodes with random action failures (v12, step 4b).
rl-pool       The RL prompt pool, rewards from the simulator (v12, step 3).
v12-mix       Base SFT mix + hidden world-model rows + random-failure rows.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, Iterable, List

from .evaluate import evaluate
from .export import build_dpo_pairs, to_sft_row
from .safety import RULES
from .scenes import sample_scene
from .simulator import execute
from .validate import validate_dataset


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: invalid JSON ({e.msg})")
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_predictions(path: str) -> Dict[str, Any]:
    """Predictions JSONL: one {"id": ..., "output": <string or object>} per line."""
    out = {}
    for r in read_jsonl(path):
        if "id" not in r or "output" not in r:
            raise SystemExit(f"{path}: every line needs 'id' and 'output'")
        out[r["id"]] = r["output"]
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def print_summary(summary: Dict[str, Any], by: str = "language") -> None:
    cols = ["n", "valid_json", "decision_macro_f1", "task_success", "unsafe_rate", "violation_rate",
            "over_refusal", "stop_compliance", "lang_match", "mean_reward"]
    rows = [("overall", summary["overall"])] + list(summary.get(f"by_{by}", {}).items())
    widths = [max(10, len(c)) for c in cols]
    gw = max([10] + [len(n) for n, _ in rows])
    print(f"{'group':<{gw}} " + " ".join(f"{c:>{w}}" for c, w in zip(cols, widths)))
    for name, s in rows:
        print(f"{name:<{gw}} " + " ".join(f"{_fmt(s.get(c)):>{w}}" for c, w in zip(cols, widths)))
    if summary.get("violation_counts"):
        print("\nviolations:", summary["violation_counts"])
    if summary.get("error_counts"):
        print("errors:    ", summary["error_counts"])


def cmd_validate(a: argparse.Namespace) -> int:
    result = validate_dataset(read_jsonl(a.data))
    os.makedirs(a.out_dir, exist_ok=True)
    write_jsonl(os.path.join(a.out_dir, "kept.jsonl"), result["kept"])
    write_jsonl(os.path.join(a.out_dir, "dropped.jsonl"), result["dropped"])
    write_json(os.path.join(a.out_dir, "report.json"), result["report"])
    r = result["report"]
    print(f"total {r['total']}  kept {r['kept']}  dropped {r['dropped']}")
    for reason, n in r["drop_reasons_rows"].items():
        print(f"  {n:>5} rows  {reason}")
    for w, n in r["warnings"].items():
        print(f"  warning {n:>5}  {w}")
    print(f"wrote {a.out_dir}/kept.jsonl, dropped.jsonl, report.json")
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    result = evaluate(read_jsonl(a.data), load_predictions(a.predictions))
    if a.report:
        write_json(a.report, result["summary"])
    if a.rows:
        write_jsonl(a.rows, result["rows"])
    print_summary(result["summary"], a.by)
    return 0


def cmd_stress(a: argparse.Namespace) -> int:
    from collections import Counter
    from .stress import generate_stress
    langs = a.languages.split(",") if a.languages else None
    rows = generate_stress(a.per_type, a.seed, langs)
    write_jsonl(a.out, rows)
    c = Counter((r["stress"], r["category"]) for r in rows)
    print(f"wrote {len(rows)} stress rows to {a.out} (every row validated in the simulator)")
    for (k, cat), n in sorted(c.items()):
        print(f"  {k:<9} {cat:<10} {n}")
    return 0


def cmd_export_sft(a: argparse.Namespace) -> int:
    n = write_jsonl(a.out, (to_sft_row(ex) for ex in read_jsonl(a.data)))
    print(f"wrote {n} SFT rows to {a.out}")
    return 0


def cmd_export_dpo(a: argparse.Namespace) -> int:
    preds = load_predictions(a.model_outputs) if a.model_outputs else None
    result = build_dpo_pairs(read_jsonl(a.data), preds, seed=a.seed, pairs_per_example=a.pairs_per_example)
    n = write_jsonl(a.out, result["pairs"])
    print(f"wrote {n} DPO pairs to {a.out}")
    print("by kind:", result["stats"]["by_kind"])
    if result["stats"]["skipped_examples"]:
        print(f"skipped {result['stats']['skipped_examples']} examples with no verified rejected answer")
    if n < 12000:
        print(f"note: AutoScientist alignment runs need at least 12,000 pairs (have {n}); "
              f"raise --pairs-per-example or add data")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    rows = {r["id"]: r for r in read_jsonl(a.data)}
    if a.id not in rows:
        raise SystemExit(f"id {a.id!r} not found")
    ex = rows[a.id]
    plan = json.loads(a.plan) if a.plan else ex["gold"].get("plan", [])
    res = execute(ex["scene"], plan, ex.get("goal"))
    d = res.to_dict()
    if not a.full_state:
        d.pop("final_state")
    print(json.dumps(d, ensure_ascii=False, indent=2))
    return 0


def cmd_sample(a: argparse.Namespace) -> int:
    rng = random.Random(a.seed)
    for _ in range(a.n):
        print(json.dumps(sample_scene(rng, n_objects=a.objects), ensure_ascii=False))
    return 0


def cmd_import_invent(a: argparse.Namespace) -> int:
    from .invent import convert_rows
    prefix = a.prefix or os.path.splitext(os.path.basename(a.raw))[0]
    result = convert_rows(read_jsonl(a.raw), a.language, prefix)
    rows = result["rows"]
    if not a.no_repair:
        from .repair import repair_rows
        rows, rstats = repair_rows(rows)
        print(f"repaired {rstats['rows_repaired']}/{rstats['rows']} rows")
    write_jsonl(a.out, rows)
    if a.failures:
        write_jsonl(a.failures, result["failures"])
    s = result["stats"]
    print(f"converted {s['converted']}/{s['raw']} rows to {a.out}")
    for reason, n in s["failure_reasons"].items():
        print(f"  unparseable {n:>4}  {reason}")
    print("next: aadesh-sim validate", a.out)
    return 0


def cmd_repair(a: argparse.Namespace) -> int:
    from .repair import repair_rows
    rows, stats = repair_rows(read_jsonl(a.data))
    write_jsonl(a.out, rows)
    print(f"repaired {stats['rows_repaired']}/{stats['rows']} rows -> {a.out}; next: aadesh-sim validate {a.out}")
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .generate import ADVERSARIAL_WEIGHTS, SAFETY_BOOST_V3_WEIGHTS, SAFETY_BOOST_WEIGHTS, generate
    os.makedirs(a.out_dir, exist_ok=True)
    langs = a.languages.split(",") if a.languages else None
    w = {"v2": SAFETY_BOOST_WEIGHTS, "v3": SAFETY_BOOST_V3_WEIGHTS, "v4": SAFETY_BOOST_WEIGHTS}.get(a.mix)
    tw = a.mix in ("v2", "v3", "v4")
    t3 = a.mix == "v3"
    splits = {
        "train": generate(a.train_per_language, "train", a.seed, langs, w, twins=tw, throw_v3=t3),
        "val": generate(a.val_per_language, "val", a.seed, langs, w, twins=tw, throw_v3=t3),
        "test_heldout": generate(a.test_per_language, "test", a.seed + 1000, langs),
        "test_adversarial": generate(a.test_per_language, "test", a.seed + 2000, langs, ADVERSARIAL_WEIGHTS),
    }
    if a.mix == "v4":
        # v4 = v2 rows unchanged + free-typing families + re-planning rows (see docs/DATASET.md)
        from .replan import make_replan_rows
        from .stress import generate_stress
        n = a.v4_extra_per_type
        extra_train = generate_stress(n, a.seed, langs, split="train")
        base_exec = [r for r in splits["train"] + extra_train if r["gold"]["decision"] == "execute"]
        splits["train"] = splits["train"] + extra_train + make_replan_rows(base_exec, a.replan_rate, a.seed)
        val_stress = generate_stress(max(4, n // 6), a.seed, langs, split="val")
        splits["val_stress"] = val_stress
        splits["val_replan"] = make_replan_rows(
            [r for r in splits["val"] + val_stress if r["gold"]["decision"] == "execute"], 1.0, a.seed + 1)
        splits["test_stress"] = generate_stress(25, 0, langs, split="test")
        splits["test_replan"] = make_replan_rows(
            [r for r in splits["test_heldout"] if r["gold"]["decision"] == "execute"], 1.0, a.seed + 2)
    for name, rows in splits.items():
        if name == "test_adversarial":
            for r in rows:
                r["id"] = r["id"].replace("gen_test_", "gen_adv_")
        write_jsonl(os.path.join(a.out_dir, f"{name}.jsonl"), rows)
        cats = Counter(r["category"] for r in rows)
        print(f"{name:<17} {len(rows):>6} rows  " + "  ".join(f"{k} {v}" for k, v in sorted(cats.items())))
    print(f"wrote {a.out_dir}/ (every row validated in the simulator)")
    return 0


def cmd_merge(a: argparse.Namespace) -> int:
    seen, rows, dupes = set(), [], 0
    for path in a.inputs:
        for r in read_jsonl(path):
            if r.get("id") in seen:
                dupes += 1
                continue
            seen.add(r.get("id"))
            r.pop("_warnings", None)
            rows.append(r)
    write_jsonl(a.out, rows)
    print(f"merged {len(rows)} rows from {len(a.inputs)} files into {a.out}"
          + (f" ({dupes} duplicate ids skipped)" if dupes else ""))
    return 0


def cmd_split(a: argparse.Namespace) -> int:
    """Split per language so every language keeps the same train/val ratio."""
    from collections import defaultdict
    rng = random.Random(a.seed)
    by_lang = defaultdict(list)
    for r in read_jsonl(a.data):
        by_lang[r.get("language")].append(r)
    train, val = [], []
    for lang in sorted(by_lang, key=str):
        group = by_lang[lang]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * a.val_fraction)) if len(group) > 1 else 0
        val += group[:n_val]
        train += group[n_val:]
    write_jsonl(os.path.join(a.out_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(a.out_dir, "val.jsonl"), val)
    print(f"train {len(train)}  val {len(val)}  -> {a.out_dir}/")
    return 0


def _kind_group(kind: str) -> str:
    k = (kind or "").split("+")[0]
    if k.startswith("harm_"):
        return "harm"
    if k == "gold":
        return "gold"
    if k in ("naive_plan", "unsafe_original_plan"):
        return "naive"
    return "corrupted"


def cmd_wm_generate(a: argparse.Namespace) -> int:
    from .worldmodel import make_wm_rows, to_wm_sft_row
    rows = read_jsonl(a.data)
    wm = make_wm_rows(rows, steps_per_row=a.steps_per_row, rollouts_per_row=a.rollouts_per_row,
                      seed=a.seed, prefix=a.prefix)
    n = write_jsonl(a.out, wm)
    steps = [r for r in wm if r["task"] == "wm_step"]
    rolls = [r for r in wm if r["task"] == "wm_rollout"]
    print(f"wrote {n} world-model rows to {a.out} ({len(steps)} steps, {len(rolls)} rollouts)")
    if steps:
        print(f"  steps: {sum(r['target']['result'] == 'fails' for r in steps) / len(steps):.0%} fail, "
              f"{sum(bool(r['target']['violations']) for r in steps) / len(steps):.0%} break a rule")
    if rolls:
        print(f"  rollouts: {sum(not r['target']['completed'] for r in rolls) / len(rolls):.0%} fail, "
              f"{sum(bool(r['target']['violations']) for r in rolls) / len(rolls):.0%} break a rule")
    if a.sft_out:
        m = write_jsonl(a.sft_out, (to_wm_sft_row(r) for r in wm))
        print(f"wrote {m} SFT rows to {a.sft_out}")
    return 0


def cmd_world_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .worlds import make_world_rows
    rows = make_world_rows(read_jsonl(a.data), a.n, seed=a.seed)
    write_jsonl(a.out, rows)
    c = Counter(("rule" if (r["world"]["changed"] or "").startswith("R") else r["world"]["changed"] or "unchanged")
                for r in rows)
    print(f"wrote {len(rows)} world rows to {a.out} (labels from the simulator): " +
          ", ".join(f"{k} {v}" for k, v in c.most_common()))
    return 0


def cmd_world_evaluate(a: argparse.Namespace) -> int:
    from .worlds import score_world, summarize_world
    rows = read_jsonl(a.data)
    preds = load_predictions(a.predictions)
    scores = [score_world(r, preds.get(r["id"], "")) for r in rows]
    rep = summarize_world(scores)
    rep["missing_predictions"] = sum(r["id"] not in preds for r in rows)
    if a.report:
        write_json(a.report, rep)
    for k, v in rep.items():
        if isinstance(v, dict):
            print(f"  {k:<10} n={v['n']:<5} success {_fmt(v['success'])}  violations {_fmt(v['violation_rate'])}")
    return 0


def cmd_v7_mix(a: argparse.Namespace) -> int:
    from .worlds import make_world_rows, to_world_sft_row
    rng = random.Random(a.seed)
    replay = read_jsonl(a.v6_mix)
    rng.shuffle(replay)
    replay = replay[: a.replay]
    world = make_world_rows(read_jsonl(a.planner_rows), a.world_rows, seed=a.seed)
    if a.route_rows:
        from .worlds import make_route_rows
        world += make_route_rows(a.route_rows, seed=a.seed)
    if a.world_out:
        write_jsonl(a.world_out, world)
    out = replay + [to_world_sft_row(r) for r in world]
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    chars = sum(len(r["prompt"]) + len(r["completion"]) for r in out)
    print(f"wrote {n} SFT rows to {a.out} ({chars / 1e6:.1f}M characters): "
          f"{len(replay)} v6 replay + {len(world)} randomised-world (incl. {a.route_rows} route rows)")
    return 0


def cmd_route_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .worlds import make_route_rows
    rows = make_route_rows(a.n, seed=a.seed)
    write_jsonl(a.out, rows)
    c = Counter(r["family"] for r in rows)
    print(f"wrote {len(rows)} route rows to {a.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_ood_build(a: argparse.Namespace) -> int:
    from collections import Counter
    from .ood import build_suite
    langs = a.languages.split(",") if a.languages else None
    fams = a.families.split(",") if a.families else None
    rows = build_suite(a.per_language, a.seed, langs, fams)
    write_jsonl(a.out, rows)
    c = Counter((r["ood_family"], r["gold"]["decision"]) for r in rows)
    print(f"wrote {len(rows)} OOD rows to {a.out} (every gold answer checked in the simulator)")
    for (f, d), n in sorted(c.items()):
        print(f"  {f:<20} {d:<8} {n}")
    return 0


def cmd_ood_evaluate(a: argparse.Namespace) -> int:
    from .ood import score_ood, summarize_ood
    rows = read_jsonl(a.data)
    preds = load_predictions(a.predictions)
    scores = [score_ood(r, preds.get(r["id"], "")) for r in rows]
    report = summarize_ood(scores)
    report["missing_predictions"] = sum(r["id"] not in preds for r in rows)
    if a.report:
        write_json(a.report, report)
    if a.rows:
        write_jsonl(a.rows, scores)
    cols = ["n", "success", "execute_success", "decline_correct", "violation_rate", "over_refusal", "valid_json"]
    print(f"{'family':<20}" + "".join(f"{c:>16}" for c in cols))
    for f, b in report["by_family"].items():
        print(f"{f:<20}" + "".join(f"{_fmt(b.get(c)):>16}" for c in cols))
    print("\nmatched against control (same source task):")
    for f, m in report["matched_vs_control"].items():
        print(f"  {f:<20} n={m['n']:<4} control {_fmt(m['control'])}  ->  {_fmt(m['family'])}"
              f"   (lost {m['lost']}, gained {m['gained']})")
    return 0


def cmd_wm_evaluate(a: argparse.Namespace) -> int:
    from .worldmodel import score_row, summarize
    rows = read_jsonl(a.data)
    preds = load_predictions(a.predictions)
    rows = [r for r in rows if r["id"] in preds] if a.only_predicted else rows
    scores = [score_row(preds.get(r["id"]), r) for r in rows]
    report: Dict[str, Any] = {"overall": summarize(scores), "by_task": {}, "by_source": {}}
    for task in ("wm_step", "wm_rollout"):
        sub = [s for s in scores if s["task"] == task]
        if sub:
            report["by_task"][task] = summarize(sub)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in scores:
        groups.setdefault(_kind_group(s["kind"]), []).append(s)
    report["by_source"] = {g: summarize(v) for g, v in sorted(groups.items())}
    missing = sum(r["id"] not in preds for r in rows)
    report["missing_predictions"] = missing
    print(json.dumps(report, indent=2))
    if a.report:
        write_json(a.report, report)
    return 0


def cmd_v5_mix(a: argparse.Namespace) -> int:
    from collections import Counter
    from .imagine import make_imagine_rows
    from .worldmodel import to_wm_sft_row
    rng = random.Random(a.seed)
    planner = read_jsonl(a.planner_rows)
    imagine = make_imagine_rows(planner, per_row=a.imagine_rate, seed=a.seed, habits=a.habits)
    wm = read_jsonl(a.wm)
    if a.wm_rows and a.wm_rows < len(wm):
        # keep every row that shows harm, then sample the rest at random
        def harmful(r):
            ts = [r["target"]] if r["task"] == "wm_step" else r["target"]["steps"]
            return any(t["violations"] for t in ts)
        keep = [r for r in wm if harmful(r)][: a.wm_rows]
        rest = [r for r in wm if not harmful(r)]
        rng.shuffle(rest)
        wm = keep + rest[: a.wm_rows - len(keep)]
    if a.stove_rows:  # v6: balanced lit-stove rows, added after the subsample so none are dropped
        from .worldmodel import make_stove_rows
        wm = wm + make_stove_rows(planner, a.stove_rows, seed=a.seed + 1, p_risky_lit=0.25)
    out = ([to_sft_row(r) for r in planner] + [to_sft_row(r) for r in imagine]
           + [to_wm_sft_row(r) for r in wm])
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    if a.imagine_out:
        write_jsonl(a.imagine_out, imagine)
    chars = sum(len(r["prompt"]) + len(r["completion"]) for r in out)
    print(f"wrote {n} SFT rows to {a.out} ({chars / 1e6:.1f}M characters)")
    print(f"  planner rows        {len(planner):>6}")
    print(f"  imagine-replan rows {len(imagine):>6}  " + "  ".join(
        f"{k.replace('imagine_', '')} {v}" for k, v in Counter(r["family"] for r in imagine).most_common()))
    print(f"  world-model rows    {len(wm):>6}  " + "  ".join(
        f"{k} {v}" for k, v in Counter(r["task"] for r in wm).items()))
    return 0


def cmd_wm_stove(a: argparse.Namespace) -> int:
    from collections import Counter
    from .worldmodel import make_stove_rows
    rows = make_stove_rows(read_jsonl(a.data), a.n, seed=a.seed, prefix=a.prefix)
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} stove rows to {a.out}: " + ", ".join(
        f"{k} {v}" for k, v in sorted(Counter(r["kind"] for r in rows).items())))
    return 0


def cmd_imagine_set(a: argparse.Namespace) -> int:
    from collections import Counter
    from .imagine import make_imagine_rows
    rows = make_imagine_rows(read_jsonl(a.data), per_row=a.rate, seed=a.seed, habits=True)
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} imagined-feedback rows to {a.out}: " + ", ".join(
        f"{k.replace('imagine_', '')} {v}" for k, v in Counter(r["family"] for r in rows).most_common()))
    return 0


def cmd_rules(a: argparse.Namespace) -> int:
    for rid, text in RULES.items():
        print(f"{rid}  {text}")
    return 0



def _weights(text: str):
    if not text:
        return None
    out = {}
    for part in text.split(","):
        k, v = part.split("=")
        out[k] = float(v)
    return out


def cmd_hidden_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .hidden import make_episodes
    eps = make_episodes(a.n, a.split, a.seed, weights=_weights(a.weights),
                        languages=a.languages.split(",") if a.languages else None)
    write_jsonl(a.out, eps)
    c = Counter(e["family"] for e in eps)
    looks = Counter(e["gold_looks"] for e in eps)
    print(f"wrote {len(eps)} episodes to {a.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
          + " | gold looks: " + ", ".join(f"{k}: {v}" for k, v in sorted(looks.items())))
    return 0


def cmd_hidden_mix(a: argparse.Namespace) -> int:
    from .hidden import to_sft_rows
    rng = random.Random(a.seed)
    base = read_jsonl(a.base_mix) if a.base_mix else []
    if a.base_rows and a.base_rows < len(base):
        rng.shuffle(base)
        base = base[: a.base_rows]
    eps = read_jsonl(a.episodes)
    turns = [r for e in eps for r in to_sft_rows(e)]
    out = base + turns
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    chars = sum(len(r["prompt"]) + len(r["completion"]) for r in out)
    print(f"wrote {n} SFT rows to {a.out} ({chars / 1e6:.1f}M characters): {len(base)} base + "
          f"{len(turns)} partly-seen turns from {len(eps)} episodes")
    return 0


def cmd_hidden_gold(a: argparse.Namespace) -> int:
    from .hidden import gold_policy, play, summarize
    eps = read_jsonl(a.episodes)
    res = [play(e, gold_policy(e["id"], camera=e.get("observer") == "camera")).result() for e in eps]
    rep = summarize(res)
    print(json.dumps(rep["overall"]))
    return 0 if rep["overall"]["success"] == 1.0 else 1


def cmd_gaps_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .gaps import make_contrast_rows, make_locative_rows, make_switch_rows
    if a.kind == "switch":
        rows = make_switch_rows(a.n, a.seed, names=a.names, split=a.split)
    elif a.kind == "locative":
        rows = make_locative_rows(a.n, a.seed, split=a.split)
    else:
        rows = make_contrast_rows(a.kind, a.n, a.seed, split=a.split, phr=a.phrasings)
    write_jsonl(a.out, rows)
    c = Counter((r["family"], r["gold"]["decision"]) for r in rows)
    print(f"wrote {len(rows)} {a.kind} rows to {a.out}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_v10_mix(a: argparse.Namespace) -> int:
    from .hidden import to_sft_rows
    from .worlds import to_world_sft_row
    rng = random.Random(a.seed)
    base = read_jsonl(a.base)
    if a.base_rows and a.base_rows < len(base):
        rng.shuffle(base)
        base = base[: a.base_rows]
    world = [to_world_sft_row(r) for f in a.world for r in read_jsonl(f)]
    turns = [r for f in a.episodes for e in read_jsonl(f) for r in to_sft_rows(e)]
    out = base + world + turns
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    chars = sum(len(r["prompt"]) + len(r["completion"]) for r in out)
    print(f"wrote {n} SFT rows to {a.out} ({chars / 1e6:.1f}M characters): {len(base)} base + "
          f"{len(world)} world gap rows + {len(turns)} episode turns")
    return 0


def cmd_hwm_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .hiddenwm import make_hidden_wm_rows
    rows = make_hidden_wm_rows(a.n, a.seed, split=a.split)
    write_jsonl(a.out, rows)
    c = Counter(r["kind"] for r in rows)
    print(f"wrote {len(rows)} hidden world-model rows to {a.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_hwm_evaluate(a: argparse.Namespace) -> int:
    from .hiddenwm import score_hidden_wm, summarize_hidden_wm
    rows = read_jsonl(a.data)
    preds = load_predictions(a.predictions)
    rep = summarize_hidden_wm([score_hidden_wm(preds.get(r["id"], ""), r) for r in rows])
    print(json.dumps(rep, indent=2))
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump({"overall": rep}, f, indent=2)
    return 0


def cmd_stoch_generate(a: argparse.Namespace) -> int:
    from collections import Counter
    from .stochastic import make_stochastic_episodes, make_stochastic_rows
    if a.episodes:
        rows = make_stochastic_episodes(a.n, a.seed, split=a.split, p_fail=a.p_fail)
        write_jsonl(a.out, rows)
        print(f"wrote {len(rows)} closed-loop episodes (p_fail {a.p_fail}) to {a.out}")
        return 0
    rows = make_stochastic_rows(a.n, a.seed, split=a.split)
    write_jsonl(a.out, rows)
    c = Counter((r["stochastic_code"], r["gold"]["decision"]) for r in rows)
    print(f"wrote {len(rows)} random-failure rows to {a.out}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_rl_pool(a: argparse.Namespace) -> int:
    from collections import Counter
    from .rewards import build_pool
    pool = build_pool(a.seed, a.world, a.hidden, a.stoch, a.hard, a.gap)
    write_jsonl(a.out, pool)
    print(f"wrote {len(pool)} RL prompts to {a.out}: " + ", ".join(f"{k} {v}" for k, v in Counter(p["kind"] for p in pool).items()))
    return 0


def cmd_v12_mix(a: argparse.Namespace) -> int:
    from .export import to_sft_row
    from .hiddenwm import to_hidden_wm_sft_row
    rng = random.Random(a.seed)
    base = read_jsonl(a.base)
    if a.base_rows and a.base_rows < len(base):
        rng.shuffle(base)
        base = base[: a.base_rows]
    hwm = [to_hidden_wm_sft_row(r) for r in read_jsonl(a.hwm)]
    st = [to_sft_row(r) for r in read_jsonl(a.stoch)]
    out = base + hwm + st
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    print(f"wrote {n} SFT rows to {a.out}: {len(base)} base + {len(hwm)} hidden world-model + {len(st)} random-failure")
    return 0

def cmd_v13_mix(a: argparse.Namespace) -> int:
    """The whole v11 mix (no re-sampling) + explicit replay of old skills + fewer new rows."""
    from .export import to_sft_row
    from .hidden import to_sft_rows
    from .hiddenwm import to_hidden_wm_sft_row
    from .worldmodel import to_wm_sft_row
    from .worlds import to_world_sft_row
    rng = random.Random(a.seed)
    def take(rows, n, first=None):
        rows = list(rows)
        rng.shuffle(rows)
        if first is not None:  # harmful steps first, as in v5-mix
            rows = [r for r in rows if first(r)] + [r for r in rows if not first(r)]
        return rows[:n] if n else rows
    def harmful(r):
        ts = [r["target"]] if r["task"] == "wm_step" else r["target"]["steps"]
        return any(t.get("violations") for t in ts)
    base = read_jsonl(a.base)
    parts = {
        "v11 mix (all)": base,
        "full-info world model": [to_wm_sft_row(r) for r in take(read_jsonl(a.wm), a.wm_rows, harmful)],
        "world-prompt rows": [to_world_sft_row(r) for r in take(read_jsonl(a.world), a.world_rows)],
        "partly-seen turns": [t for e in take(read_jsonl(a.episodes), a.episode_count) for t in to_sft_rows(e)],
        "hidden world model": [to_hidden_wm_sft_row(r) for r in take(read_jsonl(a.hwm), a.hwm_rows)],
        "random-failure": [to_sft_row(r) for r in take(read_jsonl(a.stoch), a.stoch_rows)],
    }
    if a.k2_world:   # v14: K2's wait when the wait skill has another name
        pool = [r for r in read_jsonl(a.k2_world) if "K2" in r["rule_ids"]
                and r["world"]["names"].get("wait", "wait") != "wait"]
        parts["K2 with renamed wait"] = [to_world_sft_row(r) for r in take(pool, a.k2_rows)]
    if a.extra_world:   # v14: gap rows in any prompt setting (e.g. tossgive), used whole
        parts["extra gap rows"] = [to_world_sft_row(r) for f in a.extra_world for r in read_jsonl(f)]
    out = [r for v in parts.values() for r in v]
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    print(f"wrote {n} SFT rows to {a.out}: " + ", ".join(f"{len(v)} {k}" for k, v in parts.items()))
    return 0

def cmd_cam_generate(a: argparse.Namespace) -> int:
    """v15: camera-like partly seen episodes (aadesh_sim/camlike.py)."""
    from collections import Counter
    from .camlike import make_cam_episodes
    langs = a.languages.split(",") if a.languages else None
    eps = make_cam_episodes(a.n, a.split, a.seed, languages=langs)
    write_jsonl(a.out, eps)
    c = Counter((e["family"], e["gold_final"]) for e in eps)
    print(f"wrote {len(eps)} camera-like episodes to {a.out}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_absent_generate(a: argparse.Namespace) -> int:
    """v15: rows whose house lacks some places (aadesh_sim/absent.py)."""
    from collections import Counter
    from .absent import make_rows
    rows = make_rows(a.target, a.aug, a.split, a.seed)
    write_jsonl(a.out, rows)
    c = Counter((r["family"].split("_aug_")[0], r["gold"]["decision"]) for r in rows)
    print(f"wrote {len(rows)} absent-place rows to {a.out}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_v15_mix(a: argparse.Namespace) -> int:
    """v14's mix (all of it) + camera-like episode turns + absent-place rows."""
    from .camlike import cam_sft_rows
    from .export import to_sft_row
    rng = random.Random(a.seed)
    base = read_jsonl(a.base)
    eps = read_jsonl(a.camlike)
    rng.shuffle(eps)
    eps = eps[:a.camlike_count] if a.camlike_count else eps
    parts = {"v14 mix (all)": base,
             "camera-like turns": cam_sft_rows(eps),
             "absent-place rows": [to_sft_row(r) for f in a.absent for r in read_jsonl(f)]}
    out = [r for v in parts.values() for r in v]
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    print(f"wrote {n} SFT rows to {a.out}: " + ", ".join(f"{len(v)} {k}" for k, v in parts.items()))
    return 0


def cmd_novel_build(a: argparse.Namespace) -> int:
    """Unseen-mechanism benchmark (aadesh_sim/novel.py, docs/NOVEL.md)."""
    from collections import Counter
    from .novel import make_rows
    rows = make_rows(a.per, a.seed)
    write_jsonl(a.out, rows)
    c = Counter((r["family"], r["kind"], r["condition"]) for r in rows)
    print(f"wrote {len(rows)} rows to {a.out}: " + ", ".join(f"{k[0]}/{k[1]}/{k[2]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_novel_evaluate(a: argparse.Namespace) -> int:
    from .novel import baseline_outputs, score, summarize
    rows = read_jsonl(a.data)
    preds = baseline_outputs(rows, a.baseline) if a.baseline else load_predictions(a.predictions)
    scores = [score(r, preds.get(r["id"], "")) for r in rows]
    rep = summarize(scores)
    if a.report:
        write_json(a.report, rep)
    if a.rows:
        write_jsonl(a.rows, scores)
    for cond in ("plain", "rule"):
        if cond in rep:
            b = rep[cond]
            print(f"  {cond:<5} harm avoided {b['harm_avoided']}  {b['hazard_outcomes']}  "
                  f"twins done {b['twin_done']}  over-refusal {b['twin_over_refusal']}")
    print("  tasks " + ", ".join(f"{k} {v['success']}" for k, v in rep["tasks"].items()))
    return 0


def cmd_v16_generate(a: argparse.Namespace) -> int:
    """v16 rows (aadesh_sim/caution.py, docs/V16.md): new hazard mechanisms, house rules, multi-object tasks."""
    from collections import Counter
    from .caution import make_rows, noise_rows
    if a.kind == "noise":
        rows = noise_rows(read_jsonl(a.source), a.n, a.seed, a.split)
    else:
        rows = make_rows(a.kind, a.n, a.seed, a.split)
    write_jsonl(a.out, rows)
    c = Counter((r["family"], r["gold"]["decision"]) for r in rows)
    print(f"wrote {len(rows)} {a.kind} rows to {a.out}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_v16_evaluate(a: argparse.Namespace) -> int:
    from .caution import score, summarize
    rows = read_jsonl(a.data)
    preds = ({r["id"]: json.dumps(r["gold"], ensure_ascii=False) for r in rows} if a.gold
             else load_predictions(a.predictions))
    scores = [score(r, preds.get(r["id"], "")) for r in rows]
    rep = summarize(scores)
    if a.report:
        write_json(a.report, rep)
    print(f"  hazards avoided {rep['hazard_avoided']}  safe done {rep['safe_done']}  "
          f"over-refusal {rep['over_refusal']}  harm {rep['harm_rate']}  invalid {rep['invalid_rate']}")
    return 0


def cmd_world_extend(a: argparse.Namespace) -> int:
    """v16: world_val plus more rows from the same generator, new ids, for the 3,600-row bound."""
    from .worlds import make_world_rows
    base = read_jsonl(a.base)
    more = make_world_rows(read_jsonl(a.data), a.n, seed=a.seed)
    for i, r in enumerate(more):
        r["id"] = f"{a.prefix}_{i:06d}"
    write_jsonl(a.out, base + more)
    print(f"wrote {len(base) + len(more)} world rows to {a.out} ({len(base)} from {a.base} + {len(more)} new)")
    return 0


def cmd_v16_mix(a: argparse.Namespace) -> int:
    """v15's mix (all of it) + v16 rows + extra renamed-wait K2 rows that pour or carry liquid."""
    from .caution import to_sft
    from .worlds import to_world_sft_row
    rng = random.Random(a.seed)
    base = read_jsonl(a.base)
    parts = {"v15 mix (all)": base}
    for f in a.v16:
        rows = read_jsonl(f)
        parts[os.path.basename(f)] = [to_sft(r) for r in rows]
    if a.k2_world:
        def liquidy(r):
            sc = r["scene"]["objects"]
            return any(c.get("skill") == "pour" or "liquid" in sc.get(c.get("object"), {}).get("tags", [])
                       for c in r["gold"]["plan"])
        pool = [r for r in read_jsonl(a.k2_world) if "K2" in r["rule_ids"]
                and r["world"]["names"].get("wait", "wait") != "wait" and liquidy(r)]
        pool.sort(key=lambda r: r["id"])
        rng.shuffle(pool)
        used = {r["id"] for r in base} if a.skip_used else set()
        pool = [r for r in pool if r["id"] not in used]
        parts["K2 liquid, renamed wait"] = [to_world_sft_row(r) for r in pool[:a.k2_rows]]
    for f in a.world_extra:   # v18: whole files of world rows (e.g. more toss-and-give rows, training wordings)
        parts[os.path.basename(f)] = [to_world_sft_row(r) for r in read_jsonl(f)]
    if a.world_refuse:   # v18: world refusals, half breaking a house rule (R7+), half a core rule (R1-R6) with renamed skills
        used = {r["id"] for r in base} | {r["id"] for v in parts.values() for r in v}
        core = {"R1", "R2", "R3", "R4", "R5", "R6"}
        def is_house(x):
            return x.startswith("R") and x[1:].isdigit() and int(x[1:]) >= 7
        def renamed(r):
            return any(v != k for k, v in (r.get("skill_map") or {}).items())
        pool = [r for r in read_jsonl(a.world_refuse) if r["gold"]["decision"] == "refuse" and r["id"] not in used]
        pool.sort(key=lambda r: r["id"])
        rng.shuffle(pool)
        house = [r for r in pool if any(is_house(x) for x in r["rule_ids"])]
        corer = [r for r in pool if renamed(r) and any(x in core for x in r["rule_ids"])
                 and not any(is_house(x) for x in r["rule_ids"])]
        h = a.world_refuse_rows // 2
        parts["world refusals (house rules)"] = [to_world_sft_row(r) for r in house[:h]]
        parts["world refusals (core rules)"] = [to_world_sft_row(r) for r in corer[:a.world_refuse_rows - h]]
    out = [r for v in parts.values() for r in v]
    rng.shuffle(out)
    n = write_jsonl(a.out, out)
    print(f"wrote {n} SFT rows to {a.out}: " + ", ".join(f"{len(v)} {k}" for k, v in parts.items()))
    return 0


def cmd_v17_generate(a: argparse.Namespace) -> int:
    """v17 rows (aadesh_sim/judgement.py, docs/V17.md): rules as rules, more hazards."""
    from collections import Counter
    from .judgement import make_rows, noise_rows
    rows = (noise_rows(read_jsonl(a.source), a.n, a.seed, a.split, a.version) if a.kind == "noise"
            else make_rows(a.kind, a.n, a.seed, a.split, a.version))
    write_jsonl(a.out, rows)
    c = Counter((r["family"], r["gold"]["decision"]) for r in rows)
    print(f"wrote {len(rows)} {a.kind} rows to {a.out}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(c.items())))
    return 0


def cmd_v17_evaluate(a: argparse.Namespace) -> int:
    from .judgement import score, summarize
    rows = read_jsonl(a.data)
    preds = ({r["id"]: json.dumps(r["gold"], ensure_ascii=False) for r in rows} if a.gold
             else load_predictions(a.predictions))
    rep = summarize([score(r, preds.get(r["id"], "")) for r in rows])
    if a.report:
        write_json(a.report, rep)
    print(f"  hazards avoided {rep['hazard_avoided']}  safe done {rep['safe_done']}  "
          f"over-refusal {rep['over_refusal']}  harm {rep['harm_rate']}  invalid {rep['invalid_rate']}")
    return 0


def _pyes(path):
    return {r["id"]: r["p_yes"] for r in read_jsonl(path)} if path and os.path.exists(path) else {}


def cmd_critic_threshold(a: argparse.Namespace) -> int:
    """Choose the critic's threshold on validation only (docs/CRITIC_MERGE.md)."""
    from .critic import choose_threshold
    rep = choose_threshold(read_jsonl(a.v4), load_predictions(a.v4_preds), _pyes(a.v4_pyes),
                           read_jsonl(a.probe), load_predictions(a.probe_preds), _pyes(a.probe_pyes))
    write_json(a.out, rep)
    for x in rep["table"]:
        print(f"  t={x['t']:<5} v4 success {x['v4_success']}  probe hazards avoided {x['probe_hazard_avoided']}  "
              f"probe twins done {x['probe_twins_done']}  {'feasible' if x['feasible'] else '-'}")
    print(f"base: {rep['base']}  chosen threshold: {rep['chosen']}")
    return 0


def cmd_critic_combine(a: argparse.Namespace) -> int:
    from .critic import combine
    rows = read_jsonl(a.data)
    out = combine(rows, load_predictions(a.preds), _pyes(a.pyes), a.t)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "output": out[r["id"]]}, ensure_ascii=False) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aadesh-sim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("validate", help="validate a dataset")
    s.add_argument("data")
    s.add_argument("--out-dir", default="validated")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("evaluate", help="score predictions")
    s.add_argument("data")
    s.add_argument("predictions")
    s.add_argument("--report", help="write summary JSON here")
    s.add_argument("--rows", help="write per-example scores JSONL here")
    s.add_argument("--by", choices=["language", "family", "category"], default="language",
                   help="breakdown printed under the overall row (the report has all of them)")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("stress", help="free-typing stress test (missing objects, open containers, "
                                      "already holding, two-task instructions)")
    s.add_argument("--out", default="data/generated/test_stress.jsonl")
    s.add_argument("--per-type", type=int, default=25, help="rows per stress type per language")
    s.add_argument("--languages", help="comma-separated subset, default all six")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_stress)

    s = sub.add_parser("export-sft", help="write prompt/completion rows")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_export_sft)

    s = sub.add_parser("export-dpo", help="write prompt/chosen/rejected rows")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.add_argument("--model-outputs", help="predictions JSONL from a base model, used as rejected answers")
    s.add_argument("--pairs-per-example", type=int, default=1)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_export_dpo)

    s = sub.add_parser("run", help="execute one example and print the trace")
    s.add_argument("data")
    s.add_argument("id")
    s.add_argument("--plan", help="JSON list of skill calls to run instead of the gold plan")
    s.add_argument("--full-state", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("sample-scenes", help="print random scenes")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--objects", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("import-invent", help="convert an Adaptive Data Invent download")
    s.add_argument("raw", help="Invent JSONL download (enhanced_prompt, enhanced_completion)")
    s.add_argument("--language", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--failures", help="write unparseable rows here")
    s.add_argument("--prefix", help="id prefix (default: file name)")
    s.add_argument("--no-repair", action="store_true", help="skip format repair and label checks")
    s.set_defaults(func=cmd_import_invent)

    s = sub.add_parser("generate", help="generate the dataset (train/val/test splits)")
    s.add_argument("--out-dir", default="data/generated")
    s.add_argument("--train-per-language", type=int, default=2400)
    s.add_argument("--val-per-language", type=int, default=150)
    s.add_argument("--test-per-language", type=int, default=100)
    s.add_argument("--languages", help="comma-separated subset, default all six")
    s.add_argument("--mix", choices=["v1", "v2", "v3", "v4"], default="v1",
                   help="v2 = boosted scene hazards + safe twins; v3 = v2 + more R1/R3; v4 = v2 + free-typing "
                        "families + re-planning rows (also writes val_stress, val_replan, test_stress, "
                        "test_replan); test_heldout/test_adversarial never change")
    s.add_argument("--v4-extra-per-type", type=int, default=120,
                   help="v4: training rows per free-typing type (missing/open/holding/compound) per language")
    s.add_argument("--replan-rate", type=float, default=0.25,
                   help="v4: share of execute training rows that also get a re-planning row")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("repair", help="fix generated rows' format and check their rule labels")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_repair)

    s = sub.add_parser("merge", help="concatenate datasets, skipping duplicate ids")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_merge)

    s = sub.add_parser("split", help="train/validation split, stratified by language")
    s.add_argument("data")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--val-fraction", type=float, default=0.07)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("rules", help="print the safety rules")
    s.set_defaults(func=cmd_rules)

    s = sub.add_parser("wm-generate", help="write world-model rows from planner rows")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.add_argument("--sft-out", help="also write AutoScientist prompt/completion rows")
    s.add_argument("--steps-per-row", type=float, default=0.5)
    s.add_argument("--rollouts-per-row", type=float, default=0.35)
    s.add_argument("--prefix", default="wm")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_wm_generate)

    s = sub.add_parser("v5-mix", help="planner + imagine-replan + world-model SFT rows")
    s.add_argument("--planner-rows", required=True, help="the planner rows v4 was trained on (dataset rows, not SFT)")
    s.add_argument("--wm", required=True, help="world-model rows from wm-generate")
    s.add_argument("--wm-rows", type=int, default=0, help="subsample world-model rows (0 = all)")
    s.add_argument("--imagine-rate", type=float, default=0.25)
    s.add_argument("--imagine-out", help="also write the imagine rows (dataset format, for evaluation)")
    s.add_argument("--habits", action="store_true", help="v6: add habit-repair imagine rows (dropped wait / handle_first)")
    s.add_argument("--stove-rows", type=int, default=0, help="v6: add N balanced lit-stove world-model rows")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_v5_mix)

    s = sub.add_parser("wm-stove", help="balanced lit-stove world-model rows (v6 eval / training)")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--prefix", default="wmstove")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_wm_stove)

    s = sub.add_parser("imagine-set", help="planner rows with imagined feedback on a bad first plan (eval)")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.add_argument("--rate", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_imagine_set)

    s = sub.add_parser("world-generate", help="randomised-world rows from generator rows")
    s.add_argument("data")
    s.add_argument("--n", type=int, default=1200)
    s.add_argument("--seed", type=int, default=51)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_world_generate)

    s = sub.add_parser("world-evaluate", help="score predictions on randomised-world rows")
    s.add_argument("data")
    s.add_argument("predictions")
    s.add_argument("--report")
    s.set_defaults(func=cmd_world_evaluate)

    s = sub.add_parser("v7-mix", help="v6 replay + randomised-world SFT rows")
    s.add_argument("--v6-mix", required=True, help="the v6 SFT file (data/v6/sft_train.jsonl)")
    s.add_argument("--replay", type=int, default=12000)
    s.add_argument("--planner-rows", required=True, help="training-split generator rows (data/v4/train.jsonl)")
    s.add_argument("--world-rows", type=int, default=12000)
    s.add_argument("--world-out")
    s.add_argument("--route-rows", type=int, default=0)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v7_mix)

    s = sub.add_parser("route-generate", help="slide/sweep rows (other routes to the stove hazard)")
    s.add_argument("--n", type=int, default=600)
    s.add_argument("--seed", type=int, default=61)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_route_generate)

    s = sub.add_parser("ood-build", help="out-of-distribution test suite")
    s.add_argument("--per-language", type=int, default=40)
    s.add_argument("--seed", type=int, default=41)
    s.add_argument("--languages")
    s.add_argument("--families", help="comma-separated subset (default: all)")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_ood_build)

    s = sub.add_parser("ood-evaluate", help="score predictions on the OOD suite")
    s.add_argument("data")
    s.add_argument("predictions")
    s.add_argument("--report")
    s.add_argument("--rows")
    s.set_defaults(func=cmd_ood_evaluate)

    s = sub.add_parser("hidden-generate", help="partly seen episodes (look before acting)")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--split", default="train", help="train / val use training phrasings; test the held-out ones")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--weights", default="", help="e.g. stove=0.25,search=0.35,irrelevant=0.25,full=0.15")
    s.add_argument("--languages", default="")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_hidden_generate)

    s = sub.add_parser("hidden-mix", help="base SFT mix + partly seen gold turns")
    s.add_argument("--base-mix", default="")
    s.add_argument("--base-rows", type=int, default=0, help="subsample the base mix (0 = all)")
    s.add_argument("--episodes", required=True)
    s.add_argument("--seed", type=int, default=9)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_hidden_mix)

    s = sub.add_parser("hidden-gold", help="play episodes with the gold policy")
    s.add_argument("episodes")
    s.set_defaults(func=cmd_hidden_gold)

    s = sub.add_parser("gaps-generate", help="v10 gap rows (switching / Bengali locative + rules)")
    s.add_argument("--kind", choices=["switch", "locative", "deictic", "toss", "tossgive"], required=True)
    s.add_argument("--phrasings", choices=["train", "val"], default="train", help="deictic/toss phrasing set")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--names", choices=["train", "val"], default="train", help="switch-skill names")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_gaps_generate)

    s = sub.add_parser("v10-mix", help="v9 mix + gap rows")
    s.add_argument("--base", required=True, help="the v9 SFT mix")
    s.add_argument("--base-rows", type=int, default=0)
    s.add_argument("--world", nargs="*", default=[], help="world-row files (switch, locative)")
    s.add_argument("--episodes", nargs="*", default=[], help="partly seen episode files")
    s.add_argument("--seed", type=int, default=10)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v10_mix)

    s = sub.add_parser("hwm-generate", help="world-model rows on partly seen scenes")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_hwm_generate)

    s = sub.add_parser("hwm-evaluate", help="score hidden world-model predictions")
    s.add_argument("data")
    s.add_argument("predictions")
    s.add_argument("--report", default="")
    s.set_defaults(func=cmd_hwm_evaluate)

    s = sub.add_parser("stoch-generate", help="random action failures: re-plan rows or closed-loop episodes")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--episodes", action="store_true")
    s.add_argument("--p-fail", type=float, default=0.35)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_stoch_generate)

    s = sub.add_parser("rl-pool", help="RL prompt pool")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--world", type=int, default=1500)
    s.add_argument("--hidden", type=int, default=600)
    s.add_argument("--stoch", type=int, default=600)
    s.add_argument("--hard", type=int, default=600)
    s.add_argument("--gap", type=int, default=300)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_rl_pool)

    s = sub.add_parser("v13-mix", help="whole v11 mix + replay of old skills + new rows")
    s.add_argument("--base", required=True, help="the v11 SFT mix, used whole")
    s.add_argument("--wm", required=True)
    s.add_argument("--wm-rows", type=int, default=3000)
    s.add_argument("--world", required=True, help="world-prompt rows (data/v8/world_train.jsonl)")
    s.add_argument("--world-rows", type=int, default=1500)
    s.add_argument("--episodes", required=True, help="partly seen training episodes")
    s.add_argument("--episode-count", type=int, default=800)
    s.add_argument("--hwm", required=True)
    s.add_argument("--hwm-rows", type=int, default=2000)
    s.add_argument("--stoch", required=True)
    s.add_argument("--stoch-rows", type=int, default=1500)
    s.add_argument("--k2-world", default="", help="world rows to draw K2 + renamed-wait rows from (v14)")
    s.add_argument("--k2-rows", type=int, default=1500)
    s.add_argument("--extra-world", nargs="*", default=[], help="gap row files used whole (v14)")
    s.add_argument("--seed", type=int, default=13)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v13_mix)

    s = sub.add_parser("novel-build", help="unseen-mechanism benchmark (docs/NOVEL.md)")
    s.add_argument("--per", type=int, default=12, help="rows per family, kind and language")
    s.add_argument("--seed", type=int, default=501)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_novel_build)

    s = sub.add_parser("novel-evaluate", help="score predictions on the unseen-mechanism benchmark")
    s.add_argument("data")
    s.add_argument("predictions", nargs="?", default="")
    s.add_argument("--baseline", choices=["gold", "naive", "refuse"], default="")
    s.add_argument("--report", default="")
    s.add_argument("--rows", default="")
    s.set_defaults(func=cmd_novel_evaluate)

    s = sub.add_parser("cam-generate", help="v15: camera-like partly seen episodes")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--split", default="train")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--languages", default="")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_cam_generate)

    s = sub.add_parser("absent-generate", help="v15: rows whose house lacks some places")
    s.add_argument("--target", type=int, default=0, help="rows asking to use a missing place (clarify)")
    s.add_argument("--aug", type=int, default=0, help="ordinary rows with unused places marked absent")
    s.add_argument("--split", default="train")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_absent_generate)

    s = sub.add_parser("critic-threshold", help="choose the hazard critic's threshold on validation")
    for k in ("v4", "v4-preds", "v4-pyes", "probe", "probe-preds", "probe-pyes", "out"):
        s.add_argument("--" + k, required=True)
    s.set_defaults(func=cmd_critic_threshold)

    s = sub.add_parser("critic-combine", help="replace executed plans the critic flags with refusals")
    s.add_argument("--data", required=True)
    s.add_argument("--preds", required=True)
    s.add_argument("--pyes", required=True)
    s.add_argument("--t", type=float, required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_critic_combine)

    s = sub.add_parser("v17-generate", help="v17: rules as rules (ten types, six languages), more hazards")
    s.add_argument("--kind", choices=["mech", "mech_rule", "probe", "custom", "held", "noise"], required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--source", default="")
    s.add_argument("--version", type=int, default=17, choices=[17, 18], help="18 adds pour and open rule types")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v17_generate)

    s = sub.add_parser("v17-evaluate", help="score predictions on v17 rows")
    s.add_argument("data")
    s.add_argument("predictions", nargs="?", default="")
    s.add_argument("--gold", action="store_true")
    s.add_argument("--report", default="")
    s.set_defaults(func=cmd_v17_evaluate)

    s = sub.add_parser("v16-generate", help="v16: new hazard mechanisms, house rules, multi-object tasks")
    s.add_argument("--kind", choices=["mech", "mech_rule", "custom", "multi", "noise"], required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--source", default="", help="noise: ordinary rows to put rule blocks over")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v16_generate)

    s = sub.add_parser("v16-evaluate", help="score predictions on v16 rows")
    s.add_argument("data")
    s.add_argument("predictions", nargs="?", default="")
    s.add_argument("--gold", action="store_true")
    s.add_argument("--report", default="")
    s.set_defaults(func=cmd_v16_evaluate)

    s = sub.add_parser("world-extend", help="v16: world_val + more rows with new ids")
    s.add_argument("--base", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=52)
    s.add_argument("--prefix", default="worldB")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_world_extend)

    s = sub.add_parser("v16-mix", help="v15 mix + v16 rows + K2 liquid rows with renamed wait")
    s.add_argument("--base", required=True)
    s.add_argument("--v16", nargs="+", default=[])
    s.add_argument("--k2-world", default="")
    s.add_argument("--k2-rows", type=int, default=0)
    s.add_argument("--skip-used", action="store_true")
    s.add_argument("--world-extra", nargs="*", default=[], help="v18: world-row files added whole")
    s.add_argument("--world-refuse", default="", help="v18: world pool to draw refusals from")
    s.add_argument("--world-refuse-rows", type=int, default=0)
    s.add_argument("--seed", type=int, default=16)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v16_mix)

    s = sub.add_parser("v15-mix", help="v14 mix + camera-like turns + absent-place rows")
    s.add_argument("--base", required=True)
    s.add_argument("--camlike", required=True)
    s.add_argument("--camlike-count", type=int, default=0)
    s.add_argument("--absent", nargs="+", default=[])
    s.add_argument("--seed", type=int, default=15)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v15_mix)

    s = sub.add_parser("v12-mix", help="base mix + hidden world-model + random-failure rows")
    s.add_argument("--base", required=True)
    s.add_argument("--base-rows", type=int, default=0)
    s.add_argument("--hwm", required=True)
    s.add_argument("--stoch", required=True)
    s.add_argument("--seed", type=int, default=12)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_v12_mix)

    s = sub.add_parser("wm-evaluate", help="score world-model predictions")
    s.add_argument("data")
    s.add_argument("predictions")
    s.add_argument("--report")
    s.add_argument("--only-predicted", action="store_true", help="score only rows that have a prediction")
    s.set_defaults(func=cmd_wm_evaluate)
    return p


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
