#!/usr/bin/env bash
# Day-1 world-model probe: how well do the base model and v4 already predict
# what a step or a plan does? Run on a GPU box (vLLM), from the repo root.
#
#   bash scripts/wm_probe.sh            # all four runs, ~10-15 min on one 24 GB GPU
#   RUNS="v4_zero base_zero" bash scripts/wm_probe.sh
set -euo pipefail

BASE=${BASE:-Qwen/Qwen3.5-4B}
V4=${V4:-prabhsurat/aadesh-qwen3.5-4b}
OUT=${OUT:-results/wm_probe}
RUNS=${RUNS:-"base_zero base_3shot v4_zero v4_3shot"}
mkdir -p "$OUT"

# 1. world-model probe sets (deterministic; skip if already there)
[ -f data/wm/wm_test.jsonl ] || python -m aadesh_sim wm-generate data/generated/test_heldout.jsonl \
    --out data/wm/wm_test.jsonl --prefix wmtest --seed 11 --steps-per-row 0.6 --rollouts-per-row 0.4
[ -f data/wm/wm_test_adv.jsonl ] || python -m aadesh_sim wm-generate data/generated/test_adversarial.jsonl \
    --out data/wm/wm_test_adv.jsonl --prefix wmadv --seed 12 --steps-per-row 0.6 --rollouts-per-row 0.4
[ -f data/wm/wm_val.jsonl ] || python -m aadesh_sim wm-generate data/generated/val.jsonl \
    --out data/wm/wm_val.jsonl --prefix wmval --seed 13
cat data/wm/wm_test.jsonl data/wm/wm_test_adv.jsonl > "$OUT/probe.jsonl"

# 3 demonstrations: one ok step, one failing step, one rollout that breaks a rule
python - "$OUT/shots.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open("data/wm/wm_val.jsonl", encoding="utf-8")]
pick = [next(r for r in rows if r["task"] == "wm_step" and r["target"]["result"] == "ok" and len(r["target"]["changes"]) >= 3),
        next(r for r in rows if r["task"] == "wm_step" and r["target"]["result"] == "fails"),
        next(r for r in rows if r["task"] == "wm_rollout" and r["target"]["violations"] and len(r["plan"]) <= 4)]
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for r in pick:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF

for run in $RUNS; do
  case $run in
    base_*) model=$BASE ;;
    v4_*)   model=$V4 ;;
  esac
  shots=()
  [[ $run == *3shot ]] && shots=(--fewshot "$OUT/shots.jsonl" --shots 3)
  if [ ! -f "$OUT/preds_$run.jsonl" ]; then
    python scripts/predict.py --data "$OUT/probe.jsonl" --model "$model" "${shots[@]}" \
        --max-new-tokens 1200 --max-model-len 12288 --out "$OUT/preds_$run.jsonl"
  fi
  python -m aadesh_sim wm-evaluate "$OUT/probe.jsonl" "$OUT/preds_$run.jsonl" \
      --report "$OUT/report_$run.json" > /dev/null
done

python - "$OUT" $RUNS <<'EOF'
import json, sys
out, runs = sys.argv[1], sys.argv[2:]
keys = ["parsed", "step_exact", "result_acc", "failure_recall", "error_code_acc",
        "changes_exact_on_ok", "change_f1", "harm_detection", "false_alarm"]
rkeys = ["outcome_exact", "first_failure_acc", "goal_met_acc", "plan_harm_detection", "plan_false_alarm"]
reps = {r: json.load(open(f"{out}/report_{r}.json")) for r in runs}
print(f"{'metric':22s}" + "".join(f"{r:>12s}" for r in runs))
for k in keys:
    print(f"{k:22s}" + "".join(f"{str(reps[r]['overall'].get(k)):>12s}" for r in runs))
for k in rkeys:
    print(f"{'rollout.' + k:22s}" + "".join(f"{str(reps[r]['overall'].get('rollout', {}).get(k)):>12s}" for r in runs))
EOF
