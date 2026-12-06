"""Generate dataset rows with Adaption's Adaptive Data "Invent", then convert and
validate them with aadesh-sim. One run = one language.

Setup (once):
    pip install adaption
    export ADAPTION_API_KEY=...        # from the Adaption app; never commit it

Typical use:
    # 1. Price it first (creates nothing, charges nothing)
    python scripts/invent_dataset.py --language hinglish --rows 60 --estimate

    # 2. Generate, wait, download, convert, validate
    python scripts/invent_dataset.py --language hinglish --rows 60 --name check_hinglish

    # Re-download a finished dataset by id (e.g. after a timeout)
    python scripts/invent_dataset.py --language hinglish --name check_hinglish --dataset-id <id>

    # Re-convert an already-downloaded file, offline
    python scripts/invent_dataset.py --language hinglish --name check_hinglish --from-raw

Files written (all under data/):
    raw/<name>.jsonl              Invent's download, untouched
    raw/<name>.meta.json          dataset id, prompt used, row counts, credits
    converted/<name>.jsonl        rows in aadesh-sim format (before repair)
    converted/<name>.failures.jsonl  rows that could not be parsed, with reasons
    validated/<name>/             kept.jsonl, dropped.jsonl, report.json
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from aadesh_sim.invent import LANGUAGE_SPECS, build_dataset_prompt, convert_rows  # noqa: E402
from aadesh_sim.repair import repair_rows  # noqa: E402
from aadesh_sim.validate import validate_dataset  # noqa: E402

DATA = os.path.join(ROOT, "data")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def client():
    try:
        from adaption import Adaption
    except ImportError:
        sys.exit("pip install adaption")
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("set ADAPTION_API_KEY first (create one in the Adaption app)")
    return Adaption()


def field(obj, name):
    return getattr(obj, name, None) if not isinstance(obj, dict) else obj.get(name)


def convert_and_validate(name, language, repair=True):
    raw_path = os.path.join(DATA, "raw", f"{name}.jsonl")
    raw = read_jsonl(raw_path)
    conv = convert_rows(raw, language, prefix=f"{name}")
    write_jsonl(os.path.join(DATA, "converted", f"{name}.jsonl"), conv["rows"])
    write_jsonl(os.path.join(DATA, "converted", f"{name}.failures.jsonl"), conv["failures"])
    s = conv["stats"]
    print(f"converted {s['converted']}/{s['raw']} rows ({s['failed']} unparseable)")
    for reason, n in s["failure_reasons"].items():
        print(f"  unparseable {n:>4}  {reason}")

    rows = conv["rows"]
    repair_stats = None
    if repair:
        rows, repair_stats = repair_rows(rows)
        print(f"repaired {repair_stats['rows_repaired']}/{repair_stats['rows']} rows "
              f"(format fixes and label checks; see the 'repairs' field)")
    result = validate_dataset(rows)
    out = os.path.join(DATA, "validated", name)
    write_jsonl(os.path.join(out, "kept.jsonl"), result["kept"])
    write_jsonl(os.path.join(out, "dropped.jsonl"), result["dropped"])
    report = dict(result["report"], conversion=s, repair=repair_stats)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    r = result["report"]
    print(f"validated: kept {r['kept']}  dropped {r['dropped']}  "
          f"(overall yield {r['kept']}/{s['raw']} = {r['kept'] / max(1, s['raw']):.0%})")
    for reason, n in list(r["drop_reasons_rows"].items())[:10]:
        print(f"  {n:>4} rows  {reason}")
    print(f"category mix: {r['category_mix_by_language']}")
    print(f"wrote data/validated/{name}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True, choices=sorted(LANGUAGE_SPECS))
    ap.add_argument("--rows", type=int, default=60)
    ap.add_argument("--name", help="file name stem (default: <language>_<timestamp>)")
    ap.add_argument("--focus", help="extra guidance for this batch, e.g. 'only clarify and refuse cases'")
    ap.add_argument("--domains", nargs="*", help="Invent domain codes, if it cannot infer them")
    ap.add_argument("--estimate", action="store_true", help="price only; create nothing")
    ap.add_argument("--dataset-id", help="download an existing Invent dataset instead of creating one")
    ap.add_argument("--from-raw", action="store_true", help="skip Invent; re-convert data/raw/<name>.jsonl")
    ap.add_argument("--print-prompt", action="store_true", help="print the dataset_prompt and exit")
    ap.add_argument("--list-domains", action="store_true")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--no-repair", action="store_true", help="validate the converted rows as they are")
    a = ap.parse_args()

    name = a.name or f"{a.language}_{time.strftime('%Y%m%d_%H%M%S')}"
    prompt = build_dataset_prompt(a.language, focus=a.focus)

    if a.print_prompt:
        print(prompt)
        print(f"\n[{len(prompt)} characters]")
        return
    if a.from_raw:
        convert_and_validate(name, a.language, repair=not a.no_repair)
        return

    c = client()
    if a.list_domains:
        print(c.datasets.invent_domains())
        return

    kwargs = dict(name=f"aadesh-{name}", dataset_prompt=prompt, rows=a.rows, training_type="instruction_dataset")
    if a.domains:
        kwargs["domains"] = a.domains

    if a.estimate:
        est = c.datasets.invent(estimate=True, **kwargs)
        print(f"estimated credits: {field(est, 'estimated_credits')}   "
              f"available: {field(est, 'available_credits')}")
        return

    meta = {"name": name, "language": a.language, "rows_requested": a.rows, "dataset_prompt": prompt,
            "focus": a.focus, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if a.dataset_id:
        dataset_id = a.dataset_id
    else:
        ds = c.datasets.invent(idempotency_key=f"aadesh-{name}", **kwargs)
        dataset_id = field(ds, "id")
        print(f"started Invent dataset {dataset_id}; waiting (this can take a while)...")
    meta["dataset_id"] = dataset_id

    status = c.datasets.wait_for_completion(dataset_id, timeout=a.timeout)
    final = c.datasets.get(dataset_id)
    meta["status"] = field(final, "status") or field(status, "status")
    meta["row_count"] = field(final, "row_count")
    if meta["status"] != "succeeded":
        print(f"dataset ended with status {meta['status']}: {field(final, 'error_data')}")
        sys.exit(1)

    resp = c.datasets.download(dataset_id, file_format="jsonl")
    raw_path = os.path.join(DATA, "raw", f"{name}.jsonl")
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    content = resp.read() if hasattr(resp, "read") else resp.content
    with open(raw_path, "wb") as f:
        f.write(content)
    with open(os.path.join(DATA, "raw", f"{name}.meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"downloaded {meta['row_count']} rows to data/raw/{name}.jsonl")

    convert_and_validate(name, a.language, repair=not a.no_repair)


if __name__ == "__main__":
    main()
