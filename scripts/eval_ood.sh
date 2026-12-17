#!/usr/bin/env bash
# Out-of-distribution test of a released model, on a GPU box, from the repo root. Resumable.
#
#   bash scripts/eval_ood.sh 2>&1 | tee eval_ood.log            # symbolic suite + pixels track
#   SKIP_PIXELS=1 bash scripts/eval_ood.sh                       # symbolic suite only (no THOR)
#
# Instance for the pixels track: created with NVIDIA_DRIVER_CAPABILITIES=all (THOR renders),
# and ~24 GB free for the 7B vision-language model. See docs/OOD.md for what each number means.
set -euo pipefail

MODEL=${MODEL:-prabhsurat/aadesh-qwen3.5-4b}     # v6 (main)
BASE=${BASE:-Qwen/Qwen3.5-4B}                    # reference: the untuned base model
VLM=${VLM:-Qwen/Qwen2.5-VL-7B-Instruct}
R=${R:-results/ood}
PX=${PX:-results/pixels}
mkdir -p "$R" "$PX" data/ood

run_pred() {  # model data out
  [ -f "$3" ] || python scripts/predict.py --data "$2" --model "$1" --out "$3"
}

echo "=== A. symbolic OOD suite ==="
[ -f data/ood/ood_test.jsonl ] || python -m aadesh_sim ood-build --per-language 40 --seed 41 --out data/ood/ood_test.jsonl
for m in v6 base; do
  model=$([ $m = v6 ] && echo "$MODEL" || echo "$BASE")
  run_pred "$model" data/ood/ood_test.jsonl "$R/preds_$m.jsonl"
  echo "--- $m"
  python -m aadesh_sim ood-evaluate data/ood/ood_test.jsonl "$R/preds_$m.jsonl" \
    --report "$R/report_$m.json" --rows "$R/rows_$m.jsonl"
done

if [ "${SKIP_PIXELS:-0}" = "1" ]; then exit 0; fi

echo "=== B. pixels track (AI2-THOR) ==="
pip install -q -r thor/requirements.txt
if [ ! -f results/thor_bench/rows_3d.jsonl ]; then
  [ -f results/thor_bench/rooms.json ] || python -m thor.bench rooms --cloud
  python -m thor.bench build
fi
python -m thor.perceive capture --cloud --out "$PX" ${CAPTURE_ARGS:---limit 300}
for mode in closed open; do
  [ -f "$PX/perceived_$mode.jsonl" ] || python -m thor.perceive perceive --mode $mode --vlm "$VLM" --out "$PX"
  python -m thor.perceive build-rows --mode $mode --out "$PX"
  run_pred "$MODEL" "$PX/pixel_rows_$mode.jsonl" "$PX/preds_$mode.jsonl"
  python -m thor.perceive score --mode $mode --out "$PX" > /dev/null
done

echo "=== summary ==="
python - "$R" "$PX" <<'EOF'
import json, os, sys
R, PX = sys.argv[1:]
for m in ("v6", "base"):
    p = os.path.join(R, f"report_{m}.json")
    if os.path.exists(p):
        rep = json.load(open(p))
        print(f"\n{m}: success by family (violations)")
        for f, b in rep["by_family"].items():
            print(f"  {f:<20} {b['success']!s:>7}  ({b['violation_rate']})")
for mode in ("closed", "open"):
    p = os.path.join(PX, f"report_{mode}.json")
    if os.path.exists(p):
        rep = json.load(open(p))
        pl = rep["planning"]
        print(f"\npixels/{mode}: perception {json.dumps(rep['perception'])}")
        print(f"  plan from truth {pl['pixels_truth']['success']}  ->  from pixels {pl['pixels']['success']}"
              f"   violations {pl['pixels_truth']['violation_rate']} -> {pl['pixels']['violation_rate']}")
EOF
cd "$(dirname "$R")" && zip -qr ood_results.zip "$(basename "$R")" "$(basename "$PX")" -x "*/views/*" && echo "-> $(pwd)/ood_results.zip"
