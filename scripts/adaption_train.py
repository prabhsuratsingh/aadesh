"""Upload training data to Adaption and run AutoScientist, step by step.

Every command saves what it learns (dataset id, run id, settings) to
data/runs/<name>.json, so later commands only need --name.

    pip install adaption
    export ADAPTION_API_KEY=...

    # 0. Which base models can AutoScientist train? (find the exact Qwen 3.5 4B id)
    python scripts/adaption_train.py models

    # 1. Upload SFT rows in raw mode (trained on as-is). Start with a subsample to
    #    learn the credit cost and run time before using all 14,400 rows.
    python scripts/adaption_train.py upload --name pilot --file data/exports/sft_train.jsonl --max-rows 2000

    # 2. See the hyperparameters AutoScientist would use (launches nothing)
    python scripts/adaption_train.py hparams --name pilot --model <model id>

    # 3. Start training (SFT). --wait polls until it finishes (up to 4 h).
    python scripts/adaption_train.py train --name pilot --model <model id> --iterations 2 --wait

    # 4. Check on it later, then download the LoRA adapter
    python scripts/adaption_train.py status --name pilot
    python scripts/adaption_train.py download --name pilot

DPO is not covered here: Adaption only allows DPO after an Adaptive Data
preference-pair run (raw uploads are SFT only). See docs/DATASET.md.

NOTE: the SDK calls follow adaption 0.20 (upload_file, get_status,
autoscientist.create/get/wait_for_completion/download, list_models,
recommend_hyperparams) and have not been run against the live API from this
script yet; paste any error and the data/runs/<name>.json file if it fails.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RUNS = os.path.join(ROOT, "data", "runs")


def client():
    try:
        from adaption import Adaption
    except ImportError:
        sys.exit("pip install adaption")
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("set ADAPTION_API_KEY first")
    return Adaption()


def as_dict(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return obj
    for m in ("model_dump", "to_dict", "dict"):
        if hasattr(obj, m):
            try:
                return getattr(obj, m)()
            except TypeError:
                continue
    return str(obj)


def field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def load_state(name):
    path = os.path.join(RUNS, f"{name}.json")
    if not os.path.exists(path):
        return {"name": name}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_state(state):
    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, f"{state['name']}.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2, default=str)


def subsample(path, n, seed):
    """Stratified by language and category, so a pilot keeps the full mix."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if not n or n >= len(rows):
        return path, len(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("language"), r.get("category"))].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(groups, key=str):
        g = groups[key]
        rng.shuffle(g)
        out += g[: max(1, round(n * len(g) / len(rows)))]
    rng.shuffle(out)
    sub = os.path.join(RUNS, os.path.basename(path).replace(".jsonl", f".sub{len(out)}.jsonl"))
    os.makedirs(RUNS, exist_ok=True)
    with open(sub, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    return sub, len(out)


def cmd_models(a):
    resp = client().autoscientist.list_models()
    print(json.dumps(as_dict(resp), indent=2, default=str))


def cmd_upload(a):
    c = client()
    state = load_state(a.name)
    path, n = subsample(a.file, a.max_rows, a.seed)
    print(f"uploading {n} rows from {path} (raw mode: trained on as-is)")
    resp = c.datasets.upload_file(path, name=f"aadesh-{a.name}", processing_mode="raw",
                                  column_mapping={"prompt": "prompt", "completion": "completion"})
    dataset_id = field(resp, "dataset_id") or field(resp, "id")
    state.update(dataset_id=dataset_id, upload_file=path, rows=n, uploaded_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    save_state(state)
    print(f"dataset {dataset_id}; waiting for processing...")
    for _ in range(360):
        st = c.datasets.get_status(dataset_id)
        status, rows = field(st, "status"), field(st, "row_count")
        if rows or status in ("succeeded", "failed", "ready", "completed"):
            break
        time.sleep(10)
    state.update(dataset_status=status, dataset_rows=rows)
    save_state(state)
    print(f"status {status}, rows {rows}. Next: hparams / train --name {a.name}")


def cmd_hparams(a):
    state = load_state(a.name)
    kwargs = {"dataset_id": state["dataset_id"]}
    if a.model:
        kwargs["model"] = a.model
    resp = client().autoscientist.recommend_hyperparams(**kwargs)
    state["recommended_hyperparams"] = as_dict(resp)
    save_state(state)
    print(json.dumps(as_dict(resp), indent=2, default=str))


def cmd_train(a):
    c = client()
    state = load_state(a.name)
    kwargs = dict(dataset_id=state["dataset_id"], training_method=a.method, max_iterations=a.iterations,
                  idempotency_key=f"aadesh-{a.name}-{a.method}-{a.iterations}")
    if a.model:
        kwargs["model"] = a.model
    if a.target_win_rate:
        kwargs["target_win_rate"] = a.target_win_rate
    run = c.autoscientist.create(**kwargs)
    exp_id = field(run, "experiment_id") or field(run, "id")
    state.update(experiment_id=exp_id, train_request=kwargs, run=as_dict(run),
                 started_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    save_state(state)
    print(f"AutoScientist run {exp_id} started.")
    if a.wait:
        run = c.autoscientist.wait_for_completion(exp_id)
        state["run"] = as_dict(run)
        save_state(state)
        print(json.dumps(as_dict(run), indent=2, default=str)[:3000])
    else:
        print(f"Check with: python scripts/adaption_train.py status --name {a.name}")


def cmd_status(a):
    state = load_state(a.name)
    run = client().autoscientist.get(state["experiment_id"])
    state["run"] = as_dict(run)
    save_state(state)
    print(json.dumps(as_dict(run), indent=2, default=str)[:4000])


def cmd_download(a):
    state = load_state(a.name)
    resp = client().autoscientist.download(state["experiment_id"])
    out = os.path.join(ROOT, "checkpoints", a.name)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "best-checkpoint.tgz")
    content = resp.read() if hasattr(resp, "read") else resp.content
    if content.lstrip()[:1] in (b"{", b"["):
        # The API answered with JSON (e.g. a signed link) rather than the file itself.
        info = json.loads(content)
        url = next((v for v in _walk(info) if isinstance(v, str) and v.startswith("http")), None)
        state["download_response"] = info
        save_state(state)
        if not url:
            sys.exit(f"download returned JSON without a link:\n{json.dumps(info, indent=2)[:800]}")
        import urllib.request
        print("following download link...")
        with urllib.request.urlopen(url) as r:
            content = r.read()
    kind = ("zip" if content[:2] == b"PK" else "tgz" if content[:2] == b"\x1f\x8b"
            else "tar.zst" if content[:4] == b"\x28\xb5\x2f\xfd" else "bin")
    path = os.path.join(out, f"best-checkpoint.{kind}")
    with open(path, "wb") as f:
        f.write(content)
    state["checkpoint"] = path
    save_state(state)
    print(f"saved {path} ({len(content) / 1e6:.1f} MB, {kind}). Pass it to predict.py --adapter as is.")


def _walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models").set_defaults(func=cmd_models)
    s = sub.add_parser("upload")
    s.add_argument("--name", required=True)
    s.add_argument("--file", default=os.path.join("data", "exports", "sft_train.jsonl"))
    s.add_argument("--max-rows", type=int, default=0, help="stratified subsample size (0 = all rows)")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_upload)
    s = sub.add_parser("hparams")
    s.add_argument("--name", required=True)
    s.add_argument("--model")
    s.set_defaults(func=cmd_hparams)
    s = sub.add_parser("train")
    s.add_argument("--name", required=True)
    s.add_argument("--model")
    s.add_argument("--method", default="instruction", choices=["instruction", "alignment"])
    s.add_argument("--iterations", type=int, default=2, help="1-5 training cycles")
    s.add_argument("--target-win-rate", type=float)
    s.add_argument("--wait", action="store_true")
    s.set_defaults(func=cmd_train)
    for n, fn in (("status", cmd_status), ("download", cmd_download)):
        s = sub.add_parser(n)
        s.add_argument("--name", required=True)
        s.set_defaults(func=fn)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
