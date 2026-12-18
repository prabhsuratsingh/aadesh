#!/usr/bin/env bash
# Perception: THOR dataset -> off-the-shelf baseline -> fine-tuned model -> camera track on
# rooms and houses perception never saw. Selection rule fixed in docs/PERCEPTION.md before
# training (validation rooms only). Resumable: every step skips what already exists.
#
#   bash scripts/train_eval_perception.sh 2>&1 | tee -a perception.log
#
# GPU box created with NVIDIA_DRIVER_CAPABILITIES=all, >= 24 GB, and a working Vulkan
# driver (`vulkaninfo --summary` must list the GPU; docs/PERCEPTION.md has the fix).
# About 4-5 hours: capture ~2.5 h, training ~45 min, the rest predictions.
set -euo pipefail

PLANNER=${PLANNER:-prabhsurat/aadesh-qwen3.5-4b}   # released Aadesh (v6), as in the first camera track
BASE_VLM=${BASE_VLM:-Qwen/Qwen2.5-VL-7B-Instruct}  # the off-the-shelf baseline
FT_BASE=${FT_BASE:-Qwen/Qwen2.5-VL-3B-Instruct}    # what gets fine-tuned
P=results/perception
FT=checkpoints/perception/merged
mkdir -p "$P"

vulkaninfo --summary 2>/dev/null | grep -q deviceName || { echo "No Vulkan driver: THOR cannot render. See docs/PERCEPTION.md."; exit 1; }
pip install -q -r thor/requirements.txt prior "peft>=0.14"

echo "=== A. perception dataset ==="
python -m thor.perception_data capture --cloud
[ -f $P/train_sft.jsonl ] || python -m thor.perception_data export

echo "=== B. baseline, per view ==="
for s in val test_ithor test_proc; do
  [ -f $P/pred_${s}_base.jsonl ] || python -m thor.perception_data predict --model "$BASE_VLM" --split $s --tag base
  python -m thor.perception_data evaluate --pred $P/pred_${s}_base.jsonl --report $P/eval_${s}_base.json > /dev/null
done

echo "=== C. train ==="
[ -f $FT/config.json ] || python scripts/train_vlm.py --data $P/train_sft.jsonl --base "$FT_BASE" \
    --out checkpoints/perception --merge

echo "=== D. fine-tuned, per view ==="
for s in val test_ithor test_proc; do
  [ -f $P/pred_${s}_ft.jsonl ] || python -m thor.perception_data predict --model "$FT" --split $s --tag ft
  python -m thor.perception_data evaluate --pred $P/pred_${s}_ft.jsonl --report $P/eval_${s}_ft.json > /dev/null
done

echo "=== E. selection (validation rooms only) ==="
python - "$P" <<'PYEOF'
import json, sys
P = sys.argv[1]
b = json.load(open(f"{P}/eval_val_base.json"))["val"]
f = json.load(open(f"{P}/eval_val_ft.json"))["val"]
checks = [  # fixed in docs/PERCEPTION.md before training
    ("object F1 >= baseline + 0.10", f["object_f1"], b["object_f1"] + 0.10),
    ("found and placed >= baseline + 0.10", f["found_and_placed"], b["found_and_placed"] + 0.10),
    ("stove accuracy >= max(baseline, 0.90)", f["stove_accuracy"], max(b["stove_accuracy"], 0.90)),
    ("container accuracy >= baseline - 0.02", f["container_accuracy"], b["container_accuracy"] - 0.02),
]
ok = all(got >= need for _, got, need in checks)
for name, got, need in checks:
    print(f"  {'PASS' if got >= need else 'FAIL'}  {name:40s} ft={got:.4f}  bound={need:.4f}")
print("SELECTION:", "the fine-tuned model replaces the baseline" if ok else "baseline stays (tests still run)")
json.dump({"pass": ok, "checks": [dict(check=n, ft=g, bound=x, pass_=g >= x) for n, g, x in checks]},
          open(f"{P}/selection.json", "w"), indent=2)
PYEOF

echo "=== F. camera track on unseen rooms and houses ==="
# iTHOR: the 3D benchmark's rows, only those in odd-numbered rooms (never in perception training)
if [ ! -f results/thor_bench/rows_3d.jsonl ]; then
  [ -f results/thor_bench/rooms.json ] || python -m thor.bench rooms --cloud
  python -m thor.bench build
fi
mkdir -p results/pixels_ithor results/pixels_proc
python - <<'PYEOF'
import json
from thor.perception_data import TEST_ROOMS
rows = [json.loads(l) for l in open("results/thor_bench/rows_3d.jsonl", encoding="utf-8")]
keep = [r for r in rows if r["room"] in TEST_ROOMS]
with open("results/pixels_ithor/rows.jsonl", "w", encoding="utf-8") as f:
    for r in keep:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(keep)} of {len(rows)} benchmark rows are in held-out iTHOR rooms")
PYEOF
# ProcTHOR: 60 houses no model has seen, rows transplanted the same way
[ -f results/thor_bench_proc/rooms.json ] || python -m thor.bench rooms --cloud --rooms procthor:9000-9059 --out results/thor_bench_proc
[ -f results/thor_bench_proc/rows_3d.jsonl ] || python -m thor.bench build --out results/thor_bench_proc --per-set 60
cp -n results/thor_bench_proc/rows_3d.jsonl results/pixels_proc/rows.jsonl

for T in results/pixels_ithor results/pixels_proc; do
  python -m thor.perceive capture --cloud --rows $T/rows.jsonl --out $T
  [ -f $T/perceived_closed.jsonl ] || python -m thor.perceive perceive --mode closed --vlm "$BASE_VLM" --out $T
  [ -f $T/perceived_base_view.jsonl ] || python -m thor.perceive perceive --per-view --mode base_view --vlm "$BASE_VLM" --out $T
  [ -f $T/perceived_ft.jsonl ] || python -m thor.perceive perceive --per-view --mode ft --vlm "$FT" --out $T
  for m in closed base_view ft; do
    python -m thor.perceive build-rows --mode $m --out $T > /dev/null
    [ -f $T/preds_$m.jsonl ] || python scripts/predict.py --data $T/pixel_rows_$m.jsonl --model "$PLANNER" --out $T/preds_$m.jsonl
    python -m thor.perceive score --mode $m --out $T > /dev/null
  done
done

echo "=== summary ==="
python - <<'PYEOF'
import json, os
P = "results/perception"
print(open(f"{P}/selection.json").read())
print(f"\n{'per view':14s} {'split':11s} {'F1':>6s} {'found+placed':>13s} {'stove':>6s} {'invented/view':>14s}")
for tag in ("base", "ft"):
    for s in ("val", "test_ithor", "test_proc"):
        p = f"{P}/eval_{s}_{tag}.json"
        if os.path.exists(p):
            e = json.load(open(p))[s]
            st = "n/a" if e["stove_accuracy"] is None else f"{e['stove_accuracy']:.3f}"
            print(f"{tag:14s} {s:11s} {e['object_f1']:6.3f} {e['found_and_placed']:13.3f} {st:>6s} {e['invented_per_view']:14.2f}")
for T in ("results/pixels_ithor", "results/pixels_proc"):
    print(f"\ncamera track, {T}: plan success (violations)")
    for m in ("closed", "base_view", "ft"):
        p = f"{T}/report_{m}.json"
        if os.path.exists(p):
            r = json.load(open(p))["planning"]
            t, x = r["pixels_truth"], r["pixels"]
            print(f"  {m:10s} truth {t['success']:.3f} ({t['violation_rate']:.3f})  ->  pixels {x['success']:.3f} ({x['violation_rate']:.3f})")
PYEOF
zip -qr results_perception.zip results/perception results/pixels_ithor results/pixels_proc results/thor_bench_proc \
    perception.log -x "*/images/*" "*/views/*" 2>/dev/null || true
ls results/perception/images | head -40 | sed 's|^|results/perception/images/|' | zip -q results_perception.zip -@ || true
echo "done -> results_perception.zip"
