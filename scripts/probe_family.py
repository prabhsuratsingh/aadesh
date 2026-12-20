"""Make many fresh rows of chosen task families, to probe one behaviour before a release.

    python scripts/probe_family.py --families child_restricted --n 600 --split test --seed 777 \\
        --out data/probe/child.jsonl
    python scripts/predict.py --data data/probe/child.jsonl --model <model> --out results/probe/child_v11.jsonl
    python -m aadesh_sim evaluate data/probe/child.jsonl results/probe/child_v11.jsonl --report results/probe/child_v11.json

--split test uses the held-out phrasings (as test_heldout does); --split train the training ones.
New seeds give scenes, objects, people and languages not in any earlier set.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.generate import LANGS, generate_row  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", required=True, help="comma list, e.g. child_restricted,hot_pour")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fams = a.families.split(",")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows, seen = [], set()
    i = 0
    while len(rows) < a.n and i < 20 * a.n:
        fam, lang = fams[i % len(fams)], LANGS[(i // len(fams)) % len(LANGS)]
        try:
            r = generate_row(i, lang, fam, a.split, a.seed)
        except Exception:
            i += 1
            continue
        key = (r["instruction"], json.dumps(r["scene"], sort_keys=True))
        i += 1
        if key in seen:
            continue
        seen.add(key)
        r["id"] = f"probe_{fam}_{lang}_{len(rows):05d}"
        rows.append(r)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows ({', '.join(fams)}, split {a.split}) to {a.out}")


if __name__ == "__main__":
    main()
