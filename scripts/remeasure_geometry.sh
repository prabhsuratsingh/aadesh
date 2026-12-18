#!/usr/bin/env bash
# Re-measure geometric placement after the assign_place fix, from the existing captures.
# No THOR, no vision model: reuses the stored per-view answers; only the planner runs.
# Post-hoc: the pre-registered selection already failed; this is reported as a follow-up.
#
#   bash scripts/remeasure_geometry.sh 2>&1 | tee -a remeasure.log
set -euo pipefail
PLANNER=${PLANNER:-prabhsurat/aadesh-qwen3.5-4b}
P=results/perception2
mkdir -p $P/v2_rule_v1
cp -n $P/eval_*_ft.json $P/v2_rule_v1/ 2>/dev/null || true

echo "=== geometry from THOR's own points (dataset) ==="
python -m thor.perception_data geocheck --out $P

echo "=== per view, fine-tuned model's points + fixed geometry ==="
for s in val test_ithor test_proc; do
  python -m thor.perception_data evaluate --pred $P/pred_${s}_ft.jsonl --report $P/eval_${s}_ft_fix.json --out $P > /dev/null
done

echo "=== camera track ==="
for T in results/pixels2_ithor results/pixels2_proc; do
  for m in ft_geo oracle_geo; do
    mkdir -p $T/rule_v1
    for f in perceived perception pixel_rows preds scores; do [ -f $T/${f}_$m.jsonl ] && mv $T/${f}_$m.jsonl $T/rule_v1/; done
    [ -f $T/report_$m.json ] && mv $T/report_$m.json $T/rule_v1/
  done
  python -m thor.perceive perceive --answers-from ft --geometry --mode ft_geo --out $T
  python -m thor.perceive perceive --oracle --geometry --mode oracle_geo --out $T
  for m in ft_geo oracle_geo; do
    python -m thor.perceive build-rows --mode $m --out $T > /dev/null
    python scripts/predict.py --data $T/pixel_rows_$m.jsonl --model "$PLANNER" --out $T/preds_$m.jsonl
    python -m thor.perceive score --mode $m --out $T > /dev/null
  done
done

python - <<'PYEOF'
import json
P = "results/perception2"
for s in ("val", "test_ithor", "test_proc"):
    old = json.load(open(f"{P}/v2_rule_v1/eval_{s}_ft.json"))[s]
    new = json.load(open(f"{P}/eval_{s}_ft_fix.json"))[s]
    print(f"{s:11s} model's own places {new['found_and_placed']:.3f} | geometry found+placed "
          f"{old.get('geometry_found_and_placed', float('nan')):.3f} -> {new.get('geometry_found_and_placed', float('nan')):.3f}")
for T in ("results/pixels2_ithor", "results/pixels2_proc"):
    for m in ("ft", "ft_geo", "oracle", "oracle_geo"):
        r = json.load(open(f"{T}/report_{m}.json"))
        old = f"{T}/rule_v1/report_{m}.json"
        try:
            o = json.load(open(old))["planning"]["pixels"]["success"]
            o = f"{o:.3f} -> "
        except FileNotFoundError:
            o = ""
        print(f"{T:22s} {m:11s} placed {r['perception']['found_and_placed']:.3f}  plan {o}{r['planning']['pixels']['success']:.3f} "
              f"(violations {r['planning']['pixels']['violation_rate']:.3f})")
PYEOF
zip -qr remeasure_geometry.zip results/perception2/eval_*_fix.json results/pixels2_ithor/report_*.json \
  results/pixels2_proc/report_*.json results/pixels2_ithor/rule_v1 results/pixels2_proc/rule_v1 remeasure.log 2>/dev/null || true
echo "done -> remeasure_geometry.zip"
