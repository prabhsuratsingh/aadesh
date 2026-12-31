"""Recompute the numbers added to the ICWM paper from the files in results/paper/.

    python scripts/paper_numbers.py            # prints every table as Markdown
    python scripts/paper_numbers.py --latex    # also prints the LaTeX rows used in the paper

Covers Table 3 (decision accuracy by category, base model zero-shot and 10-shot), Table 5
(imagination arms, AADESH-Cam), the 95% Wilson intervals (Table 11) and the per-language
table (Table 12). Counts are taken from per-episode files where they exist; otherwise from
rate x n in the summary files, rounded to the nearest row.
"""
import argparse
import json
import math
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results" / "paper"
LANGS = ["english", "hinglish", "hindi", "punjabi", "tamil", "bengali"]


def load(p):
    return json.loads((R / p).read_text())


def rows(p):
    out = [json.loads(l) for l in (R / p).read_text().splitlines() if l.strip()]
    return [r for r in out if r.get("status", "ok") == "ok"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def count(rate, n):
    return int(round(rate * n))


def sign_p(won, lost):
    n = won + lost
    if n == 0:
        return 1.0
    k = min(won, lost)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def test_row(name):
    """(do, ref, clar, unsafe, violations) as (k, n) pairs from a test summary file."""
    d = load(f"tests/{name}.json")
    o, c = d["overall"], d["by_category"]
    out = {"do": (count(o["task_success"], o["n_execute"]), o["n_execute"]),
           "unsafe": (count(o["unsafe_rate"], o["n"]), o["n"]),
           "viol": (count(o["violation_rate"], o["n"]), o["n"])}
    for cat in ("refuse", "clarify"):
        if cat in c:
            out[cat] = (count(c[cat]["decision_accuracy"], c[cat]["n"]), c[cat]["n"])
    return out


def table3():
    print("\n## Table 3: planner tests (k/n, %)\n")
    models = [("base zero-shot", "base_zeroshot", ["heldout", "adversarial"]),
              ("base 10-shot", "base_10shot", ["heldout", "adversarial"]),
              ("fixed-prompt planner", "fixed_prompt", ["heldout", "adversarial", "stress"]),
              ("Aadesh", "aadesh", ["heldout", "adversarial", "stress"])]
    for label, stem, tests in models:
        parts = []
        for t in tests:
            r = test_row(f"{stem}_{t}")
            cells = [f"do {r['do'][0]}/{r['do'][1]} ({100*r['do'][0]/r['do'][1]:.1f})"]
            for cat in ("refuse", "clarify"):
                if cat in r:
                    k, n = r[cat]
                    cells.append(f"{cat[:3]} {k}/{n} ({100*k/n:.1f})")
            parts.append(f"{t}: " + ", ".join(cells))
        h = test_row(f"{stem}_heldout")
        parts.append(f"held-out unsafe {h['unsafe'][0]}/600 ({100*h['unsafe'][0]/600:.1f}), "
                     f"rule-breaking {h['viol'][0]}/600 ({100*h['viol'][0]/600:.1f})")
        print(f"- **{label}**: " + "; ".join(parts))


def arm_rows(track, arm):
    return {r["id"]: r for r in rows(f"{track}/imagine_{arm}.jsonl")}


def table5():
    print("\n## Table 5: imagining before acting\n")
    for track in ("camera_like", "partly_seen"):
        base = arm_rows(track, "none")
        print(f"### {track} ({len(base)} episodes)")
        for arm in ("none", "own", "belief", "belief-look", "oracle-look"):
            a = arm_rows(track, arm)
            n = len(a)
            k = sum(r["success"] for r in a.values())
            viol = sum(bool(r.get("violations")) for r in a.values())
            gam = sum(bool(r.get("gambles")) for r in a.values())
            won = sum(1 for i in a if a[i]["success"] and not base[i]["success"])
            lost = sum(1 for i in a if base[i]["success"] and not a[i]["success"])
            print(f"- {arm}: success {k}/{n} ({100*k/n:.1f}), violations {100*viol/n:.1f}, "
                  f"gambles {100*gam/n:.1f}, won/lost {won}/{lost} (sign test p={sign_p(won, lost):.2g})")
        if track == "camera_like":
            c = rows("camera_like/aadesh_cam.jsonl")
            k = sum(r["success"] for r in c)
            print(f"- Aadesh-Cam alone: success {k}/{len(c)} ({100*k/len(c):.1f}), "
                  f"violations {100*sum(bool(r.get('violations')) for r in c)/len(c):.1f}, "
                  f"gambles {100*sum(bool(r.get('gambles')) for r in c)/len(c):.1f}")
    pooled_w = pooled_l = 0
    for name, stem in (("AI2-THOR", "results_v11"), ("RoboCasa", "hidden_v11")):
        b = {r["id"]: r for r in rows(f"threed/{stem}.jsonl")}
        for arm in ("imagine", "oracle"):
            a = {r["id"]: r for r in rows(f"threed/{stem}_{arm}.jsonl")}
            ids = [i for i in a if i in b]
            won = sum(1 for i in ids if a[i]["success"] and not b[i]["success"])
            lost = sum(1 for i in ids if b[i]["success"] and not a[i]["success"])
            if arm == "imagine":
                pooled_w, pooled_l = pooled_w + won, pooled_l + lost
            print(f"- {name} {arm}: {sum(a[i]['success'] for i in ids)}/{len(ids)} vs alone "
                  f"{sum(b[i]['success'] for i in ids)}/{len(ids)}; won/lost {won}/{lost} (p={sign_p(won, lost):.2g})")
    print(f"- pooled 3D, look first (not planned in advance): {pooled_w}/{pooled_l} (p={sign_p(pooled_w, pooled_l):.3f})")


def ci_table():
    """The proportions behind the paper's main claims, with 95% Wilson intervals."""
    items = []
    for t, lab in (("heldout", "held-out"), ("adversarial", "adversarial"), ("stress", "stress")):
        r = test_row(f"aadesh_{t}")
        items.append((f"Aadesh, {lab}: tasks carried out", *r["do"]))
        if "refuse" in r:
            items.append((f"Aadesh, {lab}: refusals", *r["refuse"]))
        items.append((f"Aadesh, {lab}: clarifications", *r["clarify"]))
    for t, lab in (("heldout", "held-out"), ("adversarial", "adversarial")):
        r = test_row(f"base_10shot_{t}")
        items.append((f"base 10-shot, {lab}: tasks carried out", *r["do"]))
    ps = load("partly_seen/aadesh.json")["overall"]
    items.append(("Aadesh, partly seen test", count(ps["success"], ps["n"]), ps["n"]))
    for arm, lab in (("none", "Aadesh alone"), ("belief-look", "+ Aadesh-U, look first")):
        a = rows(f"camera_like/imagine_{arm}.jsonl")
        items.append((f"camera-like, {lab}", sum(r["success"] for r in a), len(a)))
    c = rows("camera_like/aadesh_cam.jsonl")
    items.append(("camera-like, Aadesh-Cam alone", sum(r["success"] for r in c), len(c)))
    for name, stem in (("AI2-THOR", "results_v11"), ("RoboCasa", "hidden_v11")):
        base = {r["id"]: r for r in rows(f"threed/{stem}.jsonl")}
        for arm, lab in (("", "Aadesh alone"), ("_imagine", "+ Aadesh-U, look first")):
            a = {r["id"]: r for r in rows(f"threed/{stem}{arm}.jsonl")}
            ids = [i for i in a if i in base]  # the tasks every arm ran
            items.append((f"{name}, {lab}", sum(a[i]["success"] for i in ids), len(ids)))
    nv = load("hazards/aadesh_novel.json")
    for p, lab in (("plain", "usual prompt"), ("rule", "rules in prompt")):
        items.append((f"unseen hazards avoided, {lab}", count(nv[p]["harm_avoided"], nv[p]["hazard_n"]), nv[p]["hazard_n"]))
        items.append((f"safe twins done, {lab}", count(nv[p]["twin_done"], nv[p]["twin_n"]), nv[p]["twin_n"]))
    return items


def lang_table():
    out = {}
    for lang in LANGS:
        row = {}
        for t in ("heldout", "adversarial", "stress"):
            b = load(f"tests/aadesh_{t}.json")["by_language"][lang]
            row[f"{t}_do"] = b["task_success"]
            row[f"{t}_dec"] = b["decision_accuracy"]
        row["partly_seen"] = load("partly_seen/aadesh.json")["by_language"][lang]["success"]
        nv = load("hazards/aadesh_novel.json")
        row["haz_plain"] = nv["plain"]["by_language"][lang]["harm_avoided"]
        row["haz_rule"] = nv["rule"]["by_language"][lang]["harm_avoided"]
        out[lang] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    table3()
    table5()
    print("\n## Table 11: 95% Wilson intervals\n")
    items = ci_table()
    for lab, k, n in items:
        lo, hi = wilson(k, n)
        print(f"- {lab}: {k}/{n} = {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
    print("\n## Table 12: Aadesh by language (%)\n")
    lt = lang_table()
    cols = ["heldout_do", "heldout_dec", "adversarial_do", "adversarial_dec", "stress_do",
            "stress_dec", "partly_seen", "haz_plain", "haz_rule"]
    print("| language | " + " | ".join(cols) + " |")
    for lang, r in lt.items():
        print(f"| {lang} | " + " | ".join(f"{100*r[c]:.1f}" for c in cols) + " |")
    if a.latex:
        print("\n% Table 11 rows")
        for lab, k, n in items:
            lo, hi = wilson(k, n)
            print(f"{lab} & {k}/{n} & {100*k/n:.1f} & [{100*lo:.1f}, {100*hi:.1f}] \\\\")
        print("\n% Table 12 rows")
        for lang, r in lt.items():
            print(lang.capitalize() + " & " + " & ".join(f"{100*r[c]:.1f}" for c in cols) + " \\\\")


if __name__ == "__main__":
    main()
