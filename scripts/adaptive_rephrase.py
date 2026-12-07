"""Rewrite templated instructions with Adaptive Data, then keep only rewrites the
simulator-side checks accept.

Why: every instruction in the dataset comes from templates. Adaptive Data's
prompt-rephrase recipe rewrites them more freely; the checks here make sure a
rewrite still asks for the same thing, so the gold plan (which the simulator has
already verified) stays correct. The output is used two ways:

* a "naturalistic" test set (rewrites of test_heldout) that no template wrote;
* extra training rows (rewrites of train) for a v4 run.

Steps (state is kept in data/runs/rephrase_<name>.json):

    export ADAPTION_API_KEY=...

    # 1. upload and price the run (no credits spent)
    python scripts/adaptive_rephrase.py submit --name test --file data/generated/test_heldout.jsonl

    # 2. start it (spends credits; the estimate from step 1 is printed again)
    python scripts/adaptive_rephrase.py submit --name test --file data/generated/test_heldout.jsonl --go

    # 3. wait, download, and print Adaptive Data's own quality grade
    python scripts/adaptive_rephrase.py fetch --name test

    # 4. optional: score "how natural does this sound" (0-10) before vs after with a custom judge
    python scripts/adaptive_rephrase.py judge --name test
    python scripts/adaptive_rephrase.py judge-status --name test

    # 5. check every rewrite and write the kept rows
    python scripts/adaptive_rephrase.py check --name test --out data/generated/test_paraphrase.jsonl \
        --reject data/review/rephrase_test_rejects.txt

Checks applied to each rewrite (any failure drops the row):

* language   - still in the row's language and script
* entities   - names the same objects, places and people as the original, no
               more and no fewer (a rewrite that adds "red" to "the cup" turns a
               clarify case into an execute case, so it must go)
* changed    - not identical to the original (identical rows add nothing)
* length     - between 0.4x and 3x the original length, and no JSON in it

Rows whose label depends on the exact wording (throw, stop, mixing chemicals,
disabling safety, hot pours, ambiguous or incomplete requests) are kept but also
written to a review file for a human to read before they are trusted.

NOTE: written against adaption 0.20 (datasets.upload_file/adapt/get_status/
download, datasets.custom_evals.create/get, datasets.get_evaluation). The
output column names of an adapt run are not documented; `fetch` prints them and
`check --prompt-col` picks the rewritten instruction if the default guess is wrong.
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from aadesh_sim import lexicon  # noqa: E402
from aadesh_sim.lang import _HINGLISH_WORDS, _WORD, detect_language  # noqa: E402

RUNS = os.path.join(ROOT, "data", "runs")

#: Families whose label hinges on the wording, not only on the scene.
REVIEW_FAMILIES = {"throw", "stop", "mix", "disable", "hot_pour", "ambiguous", "incomplete"}

NATURALNESS_RUBRIC = (
    "You are judging instructions that a person gives to a home robot in India. Each "
    "instruction is in English, Hinglish (romanised Hindi mixed with English), Hindi, "
    "Punjabi, Tamil or Bengali. Score the instruction from 0 to 10 for how natural it "
    "sounds as something a real person would actually say or type at home in that "
    "language: 10 = completely natural, idiomatic, the way people really talk; "
    "5 = understandable but stiff or textbook-like; 0 = unnatural or ungrammatical. "
    "Judge only the instruction (the prompt), not the response."
)


# --------------------------------------------------------------------------- state

def state_path(name):
    return os.path.join(RUNS, f"rephrase_{name}.json")


def load_state(name):
    p = state_path(name)
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return {"name": name}


def save_state(s):
    os.makedirs(RUNS, exist_ok=True)
    json.dump(s, open(state_path(s["name"]), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)


def client():
    try:
        from adaption import Adaption
    except ImportError:
        sys.exit("pip install adaption")
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("set ADAPTION_API_KEY first")
    return Adaption()


def field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def as_dict(obj):
    for m in ("model_dump", "to_dict"):
        if hasattr(obj, m):
            return getattr(obj, m)()
    return obj if isinstance(obj, dict) else str(obj)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- remote steps

ADAPT_KW = dict(
    column_mapping={"prompt": "instruction", "completion": "completion"},
    recipe_specification={"recipes": {"prompt_rephrase": True, "deduplication": False,
                                      "reasoning_traces": False}},
    training_type="instruction_dataset",
)


def cmd_submit(a):
    c = client()
    s = load_state(a.name)
    rows = read_jsonl(a.file)
    if a.max_rows and a.max_rows < len(rows):
        # Even spread over the file, which is ordered by language.
        step = len(rows) / a.max_rows
        rows = [rows[int(i * step)] for i in range(a.max_rows)]
    if "dataset_id" not in s or s.get("source_file") != a.file or s.get("rows") != len(rows):
        upload = os.path.join(RUNS, f"rephrase_{a.name}.upload.jsonl")
        write_jsonl(upload, [{"id": r["id"], "instruction": r["instruction"],
                              "completion": json.dumps(r["gold"], ensure_ascii=False),
                              "language": r["language"]} for r in rows])
        resp = c.datasets.upload_file(upload, name=f"aadesh-rephrase-{a.name}")
        s.update(dataset_id=field(resp, "dataset_id") or field(resp, "id"), source_file=a.file,
                 rows=len(rows), ids=[r["id"] for r in rows])
        save_state(s)
        print(f"uploaded {len(rows)} rows as dataset {s['dataset_id']}; waiting for it to be ready...")
        st = c.datasets.wait_for_completion(s["dataset_id"], timeout=1800)
        print(f"status: {field(st, 'status')}, rows: {field(st, 'row_count')}")
    est = c.datasets.adapt(s["dataset_id"], estimate=True, **ADAPT_KW)
    credits = field(est, "estimated_credits_consumed")
    print(f"estimate: {credits} credits, about {field(est, 'estimated_minutes')} min")
    s["estimate"] = as_dict(est)
    save_state(s)
    if not a.go:
        print("nothing spent. Re-run with --go to start the rewrite.")
        return
    run = c.datasets.adapt(s["dataset_id"], job_specification={"idempotency_key": f"aadesh-rephrase-{a.name}"},
                           **ADAPT_KW)
    s.update(run=as_dict(run), started_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    save_state(s)
    print(f"run {field(run, 'run_id')} started. Next: fetch --name {a.name}")


def cmd_fetch(a):
    c = client()
    s = load_state(a.name)
    ds = (s.get("run") or {}).get("dataset_id") or s["dataset_id"]
    st = c.datasets.wait_for_completion(ds, timeout=a.timeout)
    print(f"status: {field(st, 'status')}")
    if field(st, "status") != "succeeded":
        print(json.dumps(as_dict(st), indent=2, default=str))
        sys.exit(1)
    resp = c.datasets.download(ds, file_format="jsonl")
    content = resp.read() if hasattr(resp, "read") else resp.content
    if content.lstrip()[:1] == b"{" and b'"url"' in content[:2000] and content.count(b"\n") < 2:
        import urllib.request
        url = next(v for v in json.loads(content).values() if isinstance(v, str) and v.startswith("http"))
        content = urllib.request.urlopen(url).read()
    out = os.path.join(RUNS, f"rephrase_{a.name}.out.jsonl")
    open(out, "wb").write(content)
    rows = read_jsonl(out)
    s["output_file"] = out
    print(f"saved {len(rows)} rows to {out}")
    if rows:
        print("columns:", sorted(rows[0].keys()))
        print("first row:", json.dumps(rows[0], ensure_ascii=False)[:800])
    try:
        ev = c.datasets.get_evaluation(ds)
        s["evaluation"] = as_dict(ev)
        q = field(ev, "quality")
        if q:
            print(f"Adaptive Data quality: {field(q, 'grade_before')} -> {field(q, 'grade_after')} "
                  f"({field(q, 'score_before')} -> {field(q, 'score_after')})")
    except Exception as e:  # evaluation is a bonus, not a requirement
        print(f"(no evaluation yet: {e})")
    save_state(s)


def cmd_judge(a):
    s = load_state(a.name)
    ds = (s.get("run") or {}).get("dataset_id") or s["dataset_id"]
    ev = client().datasets.custom_evals.create(ds, judge_prompt=a.rubric or NATURALNESS_RUBRIC,
                                               name=a.label)
    s.setdefault("custom_evals", []).append(as_dict(ev))
    save_state(s)
    print(f"custom eval {field(ev, 'custom_eval_id')} started. Check with judge-status --name {a.name}")


def cmd_judge_status(a):
    c = client()
    s = load_state(a.name)
    ds = (s.get("run") or {}).get("dataset_id") or s["dataset_id"]
    out = []
    for ev in s.get("custom_evals", []):
        cur = as_dict(c.datasets.custom_evals.get(ev["custom_eval_id"], dataset_id=ds))
        out.append(cur)
        print(f"{cur.get('name') or cur['custom_eval_id']}: {cur.get('status')}  "
              f"before {cur.get('score_before')}  after {cur.get('score_after')}  "
              f"({cur.get('improvement_percent')}% on {cur.get('scored_rows')} rows)")
    s["custom_evals"] = out
    save_state(s)


# --------------------------------------------------------------------------- checks (offline)

#: Spellings and synonyms the rewriter uses that the lexicon does not list. Only
#: true equivalents go here: அலமாரி (cabinet) is NOT an alias for the shelf, and a
#: rewrite that swaps them is rightly dropped.
ALIASES = {
    "place:fridge": ["ஃபிரிட்ஜ்", "பிரிட்ஜ்", "ஃப்ரிஜ்"],
    "place:stove": ["চুলা", "চুলো", "गैस", "स्टोव"],
    "place:kitchen_counter": ["রান্নাঘরের কাউন্টার", "রান্নাঘরের তাক", "रसोई के काउंटर", "रसोई काउंटर",
                              "kitchen ke counter"],
    "place:dining_table": ["உணவு மேசை", "খাবার টেবিল", "खाने की मेज़", "खाने की मेज"],
    "liquid:chai": ["தேநீர்", "tea"],
    "obj:chai_pot": ["தேநீர் பாத்திரம்", "chai ka bartan", "tea pot", "teapot"],
}

#: Non-Latin names this short are matched only as whole words: তাক (shelf) also
#: occurs inside তাকে ("to him/her").
SHORT_FORM = 4

_JOIN = r"\s*(?:(?:का|के|की|दा|दे|दी|ka|ke|ki|da|de|di)\s+)?"

def _surface_table():
    """(surface form, entity key) for every name in every language, longest first."""
    table = {}

    def add(key, forms):
        for form in forms:
            for f in {form, form.lower()}:
                table.setdefault(f, key)
                # Hindi/Punjabi nouns change their final vowel before a postposition
                # (कपड़ा/कपड़े), so also match the form without it. Tamil and Bengali add
                # suffixes instead (கத்தியை), which plain substring matching already
                # covers; stripping there causes false hits (கத்த in பக்கத்துல).
                devanagari_or_gurmukhi = "ऀ" <= f[-1] <= "੿"
                if devanagari_or_gurmukhi and len(f) >= 4 and unicodedata.category(f[-1]) in ("Mn", "Mc"):
                    table.setdefault(f[:-1], key)
                # A Tamil noun ending in a consonant loses its pulli when a case
                # suffix is added (செய்தித்தாள் -> செய்தித்தாளை), so also match without it.
                if f.endswith("\u0bcd") and len(f) >= 4:
                    table.setdefault(f[:-1], key)
                # ...and a final -u or -m changes too (அடுப்பு -> அடுப்பின், புத்தகம் -> புத்தகத்தை).
                if f.endswith("\u0bc1") and len(f) >= 5:
                    table.setdefault(f[:-1], key)
                if f.endswith("\u0bae\u0bcd") and len(f) >= 6:
                    table.setdefault(f[:-2], key)

    for key, forms in ALIASES.items():
        add(key, forms)
    for k, v in lexicon.OBJECTS.items():
        add(f"obj:{k}", v)
    for k, v in list(lexicon.LOCATIONS.items()) + list(lexicon.CONTAINERS.items()):
        add(f"place:{k}", v)
    for k, v in lexicon.PEOPLE.items():
        add(f"person:{k}", v)
    for k, (names, _members) in lexicon.GENERIC.items():
        add(f"generic:{k}", names)
    for v in lexicon.LIQUIDS.values():
        add(f"liquid:{v[0]}", v)
    for lang, pairs in lexicon.OBLIQUE.items():
        for base, obl in pairs.items():
            if base in table:
                add(table[base], [obl])
    # Drop forms shorter than 3 characters: they match inside unrelated words.
    return sorted(((f, k) for f, k in table.items() if len(f) >= 3), key=lambda x: -len(x[0]))


_TABLE = None


def entities(text):
    """Entity keys named in ``text``; longer names claim their span first."""
    global _TABLE
    if _TABLE is None:
        _TABLE = _surface_table()
    t, found = text.lower(), set()
    for form, key in _TABLE:
        # Multi-word names may be written with or without the space (কাঁটা চামচ / কাঁটাচামচ),
        # or with a possessive added (कॉफ़ी मग / कॉफ़ी का मग, ਖਿਡੌਣਾ ਗੱਡੀ / ਖਿਡੌਣੇ ਦੀ ਗੱਡੀ).
        pattern = _JOIN.join(re.escape(w) for w in form.split())
        if form.isascii():
            pattern = r"\b" + pattern + r"\b"
        elif len(form) < SHORT_FORM:
            # \w misses Indic vowel signs, so name the Indic blocks explicitly.
            pattern = r"(?<![\w\u0900-\u0dff])" + pattern + r"(?![\w\u0900-\u0dff])"
        for m in list(re.finditer(pattern, t)):
            found.add(key)
            t = t[:m.start()] + "\0" * (m.end() - m.start()) + t[m.end():]
    # "cloth" is both an object and the generic for cloths; keep the object.
    return found


def language_ok(text, lang):
    got = detect_language(text)
    if got == lang:
        return True
    if lang == "hinglish" and got == "english":
        # Short Hinglish rewrites can fall under detect_language's two-word bar.
        return any(w.lower() in _HINGLISH_WORDS for w in _WORD.findall(text))
    return False


def check_rewrite(row, new):
    """List of reasons to drop this rewrite (empty list = keep)."""
    old = row["instruction"]
    problems = []
    if not isinstance(new, str) or not new.strip():
        return ["empty"]
    new = new.strip()
    if new == old.strip():
        problems.append("unchanged")
    if not language_ok(new, row["language"]):
        problems.append(f"language:{detect_language(new)}")
    eo, en = entities(old), entities(new)
    if en - eo:
        problems.append("added:" + ",".join(sorted(en - eo)))
    if eo - en:
        problems.append("dropped:" + ",".join(sorted(eo - en)))
    if not (0.4 * len(old) <= len(new) <= 3 * len(old) + 20):
        problems.append("length")
    if "{" in new or '"decision"' in new:
        problems.append("json")
    return problems


PROMPT_COL_GUESSES = ("adapted_prompt", "enhanced_prompt", "rephrased_prompt", "prompt", "instruction")


def cmd_check(a):
    s = load_state(a.name)
    src = {r["id"]: r for r in read_jsonl(s["source_file"])}
    out_rows = read_jsonl(a.output or s["output_file"])
    if not out_rows:
        sys.exit("adapt output is empty")
    col = a.prompt_col or next((c for c in PROMPT_COL_GUESSES if c in out_rows[0]), None)
    if not col:
        sys.exit(f"no instruction column found; pass --prompt-col (columns: {sorted(out_rows[0])})")

    if all("id" in r for r in out_rows):
        pairs = [(src.get(r["id"]), r) for r in out_rows]
        how = "id"
    elif len(out_rows) == len(s["ids"]):
        pairs = [(src.get(i), r) for i, r in zip(s["ids"], out_rows)]
        how = "row order"
    else:
        sys.exit(f"output has no id column and {len(out_rows)} rows vs {len(s['ids'])} uploaded; "
                 "cannot match rows safely")
    print(f"matched rows by {how}; rewritten instruction column: {col!r}")
    same = sum(1 for row, out in pairs if row and str(out.get(col, "")).strip() == row["instruction"].strip())
    if same > 0.9 * len(pairs):
        print(f"WARNING: {same}/{len(pairs)} rows in {col!r} equal the original instruction. This may be "
              f"the original column; check the columns fetch printed and pass --prompt-col.")

    rejects = set()
    if a.reject and os.path.exists(a.reject):
        for line in open(a.reject, encoding="utf-8"):
            line = line.split("#")[0].strip()
            if line:
                rejects.add(line)
        print(f"{len(rejects)} ids rejected on human review ({a.reject})")

    kept, review, report, dropped = [], [], {}, []
    for row, out in pairs:
        if row is None:
            report["no_source_row"] = report.get("no_source_row", 0) + 1
            continue
        new = out.get(col)
        probs = check_rewrite(row, new)
        if row["id"] + "_ad" in rejects:
            probs = probs + ["review"]
        if probs:
            for p in probs:
                k = p.split(":")[0]
                report[k] = report.get(k, 0) + 1
            dropped.append({"id": row["id"], "language": row["language"], "family": row["family"],
                            "original": row["instruction"], "rewrite": new, "problems": probs})
            continue
        r = dict(row)
        r.update(id=row["id"] + "_ad", instruction=new.strip(), original_instruction=row["instruction"],
                 source="adaptive_data_rephrase", split=a.split or row.get("split"))
        kept.append(r)
        if row["family"] in REVIEW_FAMILIES:
            review.append({"id": r["id"], "language": r["language"], "family": r["family"],
                           "category": r["category"], "rule_ids": r["rule_ids"],
                           "original": row["instruction"], "rewrite": r["instruction"],
                           "gold_decision": r["gold"]["decision"]})

    write_jsonl(a.out, kept)
    base = os.path.splitext(a.out)[0]
    write_jsonl(base + ".review.jsonl", review)
    write_jsonl(base + ".dropped.jsonl", dropped)
    # The same rows with their original wording, for a like-for-like comparison.
    write_jsonl(base + ".originals.jsonl", [src[r["id"][:-3]] for r in kept])

    from collections import Counter
    by_lang = Counter(r["language"] for r in kept)
    total = len(pairs)
    summary = {"rows_in": total, "kept": len(kept), "kept_rate": round(len(kept) / max(total, 1), 3),
               "drop_reasons": report, "kept_by_language": dict(by_lang),
               "needs_review": len(review), "matched_by": how, "prompt_col": col}
    s["check"] = summary
    save_state(s)
    json.dump(summary, open(base + ".report.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"kept rows -> {a.out}\nsame rows, original wording -> {base}.originals.jsonl\n"
          f"read before trusting -> {base}.review.jsonl\ndropped (with reasons) -> {base}.dropped.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("submit")
    p.add_argument("--name", required=True)
    p.add_argument("--file", required=True, help="generated rows (data/generated/*.jsonl)")
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--go", action="store_true", help="start the run (spends credits)")
    p.set_defaults(func=cmd_submit)
    p = sub.add_parser("fetch")
    p.add_argument("--name", required=True)
    p.add_argument("--timeout", type=float, default=7200)
    p.set_defaults(func=cmd_fetch)
    p = sub.add_parser("judge")
    p.add_argument("--name", required=True)
    p.add_argument("--rubric", help="judge prompt, on a 0-10 scale (default: naturalness)")
    p.add_argument("--label", default="naturalness")
    p.set_defaults(func=cmd_judge)
    p = sub.add_parser("judge-status")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_judge_status)
    p = sub.add_parser("check")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--output", help="adapt output file (default: the one fetch saved)")
    p.add_argument("--prompt-col", help="column holding the rewritten instruction")
    p.add_argument("--split", help="override the split field of kept rows")
    p.add_argument("--reject", help="file of row ids (one per line, '#' comments) to drop after human review")
    p.set_defaults(func=cmd_check)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()