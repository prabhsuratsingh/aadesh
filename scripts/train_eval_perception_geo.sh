#!/usr/bin/env bash
# Perception v2: points + depth + the furniture map decide where objects are.
# Recaptures the THOR dataset with depth and instance masks, retrains the 3B per-view model
# to give a point for each object, and runs the camera track with six perception arms,
# including THOR's own answers (the oracle) as a check on the geometry and the ceiling.
# Selection rule fixed in docs/PERCEPTION.md before training. Resumable.
#
#   bash scripts/train_eval_perception_geo.sh 2>&1 | tee -a perception_geo.log
#
# GPU box: NVIDIA_DRIVER_CAPABILITIES=all, >= 24 GB, a working Vulkan driver.
# About 5-6 hours (capture with depth and masks is the slow part).
set -euo pipefail

PLANNER=${PLANNER:-prabhsurat/aadesh-qwen3.5-4b}
BASE_VLM=${BASE_VLM:-Qwen/Qwen2.5-VL-7B-Instruct}
FT_BASE=${FT_BASE:-Qwen/Qwen2.5-VL-3B-Instruct}
P=results/perception2
FT=checkpoints/perception2/merged
mkdir -p "$P"

vulkaninfo --summary 2>/dev/null | grep -q deviceName || { echo "No Vulkan driver: THOR cannot render. See docs/PERCEPTION.md."; exit 1; }
pip install -q -r thor/requirements.txt prior "peft>=0.14"

echo "=== A. dataset with depth, masks and points ==="
# a quick look first: two room samples, then the geometry check on THOR's own points
python -m thor.perception_data capture --cloud --out $P --splits val --eval-samples 1
python -m thor.perception_data geocheck --out $P
python -m thor.perception_data capture --cloud --out $P
[ -f $P/train_sft.jsonl ] || python -m thor.perception_data export --out $P

echo "=== B. baseline (7B, zero-shot, per view) ==="
for s in val test_ithor test_proc; do
  [ -f $P/pred_${s}_base.jsonl ] || python -m thor.perception_data predict --model "$BASE_VLM" --split $s --tag base --out $P
  python -m thor.perception_data evaluate --pred $P/pred_${s}_base.jsonl --report $P/eval_${s}_base.json --out $P > /dev/null
done

echo "=== C. train (3B, points + places) ==="
[ -f $FT/config.json ] || python scripts/train_vlm.py --data $P/train_sft.jsonl --base "$FT_BASE" \
    --out checkpoints/perception2 --merge

echo "=== D. fine-tuned, per view ==="
for s in val test_ithor test_proc; do
  [ -f $P/pred_${s}_ft.jsonl ] || python -m thor.perception_data predict --model "$FT" --split $s --tag ft --out $P
  python -m thor.perception_data evaluate --pred $P/pred_${s}_ft.jsonl --report $P/eval_${s}_ft.json --out $P > /dev/null
done

echo "=== E. selection (validation rooms only) ==="
python - "$P" <<'PYEOF'
import json, sys
P = sys.argv[1]
b = json.load(open(f"{P}/eval_val_base.json"))["val"]
f = json.load(open(f"{P}/eval_val_ft.json"))["val"]
checks = [  # fixed in docs/PERCEPTION.md before training
    ("A1 object F1 >= baseline + 0.10", f["object_f1"], b["object_f1"] + 0.10),
    ("A2 found and placed >= baseline + 0.10", f["found_and_placed"], b["found_and_placed"] + 0.10),
    ("A3 stove accuracy >= max(baseline, 0.90)", f["stove_accuracy"] or 0.0, max(b["stove_accuracy"] or 0.0, 0.90)),
    ("A4 container accuracy >= baseline - 0.02", f["container_accuracy"], b["container_accuracy"] - 0.02),
    ("A5 points on the object >= 0.80", f.get("point_on_object", 0.0), 0.80),
    ("B1 geometry found+placed >= model's own + 0.10", f.get("geometry_found_and_placed", 0.0),
     f["found_and_placed"] + 0.10),
]
res = [(n, g, x, g >= x) for n, g, x in checks]
for n, g, x, ok in res:
    print(f"  {'PASS' if ok else 'FAIL'}  {n:48s} value={g:.4f}  bound={x:.4f}")
model_ok = all(ok for n, _, _, ok in res if n.startswith("A"))
geo_ok = res[-1][3]
print("SELECTION A:", "the fine-tuned model replaces the baseline" if model_ok else "baseline stays")
print("SELECTION B:", "geometry decides places" if geo_ok else "the model's own places stay")
json.dump({"model_pass": model_ok, "geometry_pass": geo_ok,
           "checks": [dict(check=n, value=g, bound=x, pass_=ok) for n, g, x, ok in res]},
          open(f"{P}/selection.json", "w"), indent=2)
PYEOF

echo "=== F. camera track: six perception arms on unseen rooms and houses ==="
if [ ! -f results/pixels_ithor/rows.jsonl ]; then
  [ -f results/thor_bench/rows_3d.jsonl ] || { python -m thor.bench rooms --cloud; python -m thor.bench build; }
  mkdir -p results/pixels_ithor
  python - <<'PYEOF'
import json
from thor.perception_data import TEST_ROOMS
rows = [json.loads(l) for l in open("results/thor_bench/rows_3d.jsonl", encoding="utf-8")]
with open("results/pixels_ithor/rows.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        if r["room"] in TEST_ROOMS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
PYEOF
fi
if [ ! -f results/thor_bench_proc/rows_3d.jsonl ]; then
  python -m thor.bench rooms --cloud --rooms procthor:9000-9059 --out results/thor_bench_proc
  python -m thor.bench build --out results/thor_bench_proc --per-set 60
fi
mkdir -p results/pixels2_ithor results/pixels2_proc
cp -n results/pixels_ithor/rows.jsonl results/pixels2_ithor/rows.jsonl
cp -n results/thor_bench_proc/rows_3d.jsonl results/pixels2_proc/rows.jsonl

for T in results/pixels2_ithor results/pixels2_proc; do
  python -m thor.perceive capture --cloud --rows $T/rows.jsonl --out $T
  [ -f $T/perceived_closed.jsonl ]     || python -m thor.perceive perceive --mode closed --vlm "$BASE_VLM" --out $T
  [ -f $T/perceived_base_view.jsonl ]  || python -m thor.perceive perceive --per-view --mode base_view --vlm "$BASE_VLM" --out $T
  [ -f $T/perceived_ft.jsonl ]         || python -m thor.perceive perceive --per-view --mode ft --vlm "$FT" --out $T
  [ -f $T/perceived_ft_geo.jsonl ]     || python -m thor.perceive perceive --per-view --geometry --mode ft_geo --vlm "$FT" --out $T
  [ -f $T/perceived_oracle.jsonl ]     || python -m thor.perceive perceive --oracle --mode oracle --out $T
  [ -f $T/perceived_oracle_geo.jsonl ] || python -m thor.perceive perceive --oracle --geometry --mode oracle_geo --out $T
  for m in closed base_view ft ft_geo oracle oracle_geo; do
    python -m thor.perceive build-rows --mode $m --out $T > /dev/null
    [ -f $T/preds_$m.jsonl ] || python scripts/predict.py --data $T/pixel_rows_$m.jsonl --model "$PLANNER" --out $T/preds_$m.jsonl
    python -m thor.perceive score --mode $m --out $T > /dev/null
  done
done

echo "=== summary ==="
python - <<'PYEOF'
import json, os
P = "results/perception2"
print(open(f"{P}/selection.json").read())
print(f"\n{'per view':6s} {'split':11s} {'F1':>6s} {'placed(model)':>14s} {'placed(geometry)':>17s} {'point ok':>9s} {'stove':>6s}")
for tag in ("base", "ft"):
    for s in ("val", "test_ithor", "test_proc"):
        p = f"{P}/eval_{s}_{tag}.json"
        if os.path.exists(p):
            e = json.load(open(p))[s]
            st = "n/a" if e["stove_accuracy"] is None else f"{e['stove_accuracy']:.3f}"
            print(f"{tag:6s} {s:11s} {e['object_f1']:6.3f} {e['found_and_placed']:14.3f} "
                  f"{e.get('geometry_found_and_placed', float('nan')):17.3f} {e.get('point_on_object', float('nan')):9.3f} {st:>6s}")
for T in ("results/pixels2_ithor", "results/pixels2_proc"):
    print(f"\ncamera track, {T}: perception found+placed | plan success (violations)")
    for m in ("closed", "base_view", "ft", "ft_geo", "oracle", "oracle_geo"):
        p = f"{T}/report_{m}.json"
        if os.path.exists(p):
            r = json.load(open(p))
            t, x = r["planning"]["pixels_truth"], r["planning"]["pixels"]
            print(f"  {m:11s} {r['perception']['found_and_placed']:.3f} | truth {t['success']:.3f} -> pixels "
                  f"{x['success']:.3f} ({x['violation_rate']:.3f})")
PYEOF
zip -qr results_perception_geo.zip results/perception2 results/pixels2_ithor results/pixels2_proc perception_geo.log \
    -x "*/images/*" "*/views/*" 2>/dev/null || true
ls results/perception2/images | grep -v depth | head -30 | sed 's|^|results/perception2/images/|' | zip -q results_perception_geo.zip -@ || true
echo "done -> results_perception_geo.zip"
