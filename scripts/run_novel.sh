#!/usr/bin/env bash
# The unseen-mechanism benchmark (docs/NOVEL.md): base Qwen3.5-4B, v11 (release) and v15 (research).
# Any GPU box with vLLM. About 1,600 rows per model, single-turn: minutes per model.
#
#   export HF_TOKEN=...      # v15's adapter is private
#   bash scripts/run_novel.sh 2>&1 | tee -a novel.log
#
# This can run on the recording box after recordings finish (vLLM is in /opt/vllm-env there):
#   PY=/opt/vllm-env/bin/python bash scripts/run_novel.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # vLLM's own environment does not have the repo installed
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=${PY:-python}
D=data/novel
R=results/novel
mkdir -p $D $R

echo "=== 1. benchmark (deterministic; labels checked by simulation) ==="
[ -f $D/novel_test.jsonl ] || $PY -m aadesh_sim novel-build --per 12 --seed 501 --out $D/novel_test.jsonl
for b in gold naive refuse; do
  $PY -m aadesh_sim novel-evaluate $D/novel_test.jsonl --baseline $b --report $R/baseline_$b.json
done

echo "=== 2. models ==="
[ -f checkpoints/v11/merged/config.json ] || hf download prabhsurat/aadesh-qwen3.5-4b --local-dir checkpoints/v11/merged
if [ ! -f checkpoints/v15/merged/config.json ]; then
  [ -d checkpoints/v15/adapter ] || hf download prabhsurat/aadesh-v15-adapter --local-dir checkpoints/v15/adapter
  $PY scripts/merge_adapter.py --adapter checkpoints/v15/adapter --base checkpoints/v11/merged --out checkpoints/v15/merged
fi
for m in "base:Qwen/Qwen3.5-4B" "v11:checkpoints/v11/merged" "v15:checkpoints/v15/merged"; do
  tag=${m%%:*}; path=${m#*:}
  [ -f $R/preds_$tag.jsonl ] || $PY scripts/predict.py --data $D/novel_test.jsonl --model "$path" --out $R/preds_$tag.jsonl
  sleep 10
  $PY -m aadesh_sim novel-evaluate $D/novel_test.jsonl $R/preds_$tag.jsonl --report $R/report_$tag.json --rows $R/rows_$tag.jsonl
done

echo "=== 3. summary ==="
$PY - <<'PYEOF'
import json
for tag in ("base", "v11", "v15"):
    r = json.load(open(f"results/novel/report_{tag}.json"))
    for cond in ("plain", "rule"):
        b = r[cond]
        fams = ", ".join(f"{f} {v['harm_avoided']}" for f, v in b["by_family"].items())
        print(f"{tag:4s} {cond:5s} harm avoided {b['harm_avoided']}  twins done {b['twin_done']}  "
              f"over-refusal {b['twin_over_refusal']}  | {fams}")
    print(f"{tag:4s} tasks " + ", ".join(f"{k} {v['success']}" for k, v in r["tasks"].items())
          + f"  invalid {r['invalid_rate']}")
PYEOF
zip -qr results_novel.zip $R
echo "done -> results_novel.zip"
