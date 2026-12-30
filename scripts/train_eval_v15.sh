#!/usr/bin/env bash
# v15 (docs/V15.md): v14's recipe (SFT from v11 on v14's whole mix) plus two new parts aimed at the
# 3D tracks' failures: camera-like partly seen episodes (most places start unseen, looks can miss,
# fixed answers look first, put things down before opening) and houses that lack some places
# (scene field "absent_places"). v14's 39 checks unchanged + N6 (camera-like) + N7 (absent places),
# fixed before training. Resumable.
#
#   HF_TOKEN=... bash scripts/train_eval_v15.sh 2>&1 | tee -a v15.log
#
# Set HF_TOKEN: v11 comes from the release repo, v14's private adapter is fetched for the comparison.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

V11=${V11:-checkpoints/v11/merged}
V14_ADAPTER=${V14_ADAPTER:-prabhsurat/aadesh-v14-adapter}
H=data/hidden
G=data/gaps
V=data/v12
W=data/v14
F=data/v15
R=results/v15
mkdir -p $W $F data/v8 data/v8eval data/ood $H $G $V $R

run_pred() {  # model data out [extra]
  local model=$1 data=$2 out=$3; shift 3
  [ -f "$out" ] || python scripts/predict.py --data "$data" --model "$model" --out "$out" "$@"
  sleep 15
}
run_hid() {   # model data out-prefix [--full-info]
  local model=$1 data=$2 out=$3; shift 3
  [ -f "$out.json" ] || python scripts/run_hidden.py --data "$data" --model "$model" --out "$out.jsonl" --report "$out.json" "$@"
  sleep 15
}
WM=(--max-new-tokens 1200 --max-model-len 12288)

pip install -q "peft>=0.14" accelerate
# v11 = the Hugging Face main branch since 2026-12-23
[ -f "$V11/config.json" ] || hf download prabhsurat/aadesh-qwen3.5-4b --local-dir "$V11"

echo "=== 0. data (deterministic) ==="
[ -f data/v4/train.jsonl ] && [ -f data/v4/val_replan.jsonl ] || python -m aadesh_sim generate --out-dir data/v4 --mix v4 > /dev/null
[ -f data/wm/wm_train.jsonl ] || python -m aadesh_sim wm-generate data/v4/train.jsonl --out data/wm/wm_train.jsonl --prefix wmtrain --seed 14
[ -f data/v6/sft_train.jsonl ] || python -m aadesh_sim v5-mix --planner-rows data/v4/train.jsonl --wm data/wm/wm_train.jsonl \
    --wm-rows 6000 --habits --stove-rows 2000 --out data/v6/sft_train.jsonl
[ -f data/v8/sft_train.jsonl ] || python -m aadesh_sim v7-mix --v6-mix data/v6/sft_train.jsonl --replay 12000 \
    --planner-rows data/v4/train.jsonl --world-rows 12000 --route-rows 2500 --world-out data/v8/world_train.jsonl \
    --seed 8 --out data/v8/sft_train.jsonl
[ -f data/v8eval/world_val.jsonl ] || python -m aadesh_sim world-generate data/v4/val.jsonl --n 1200 --seed 51 --out data/v8eval/world_val.jsonl
[ -f data/v8eval/route_val.jsonl ] || python -m aadesh_sim route-generate --n 600 --seed 61 --out data/v8eval/route_val.jsonl
[ -f data/wm/wm_val.jsonl ] || python -m aadesh_sim wm-generate data/generated/val.jsonl --out data/wm/wm_val.jsonl --prefix wmval --seed 13
[ -f data/ood/ood_test.jsonl ] || python -m aadesh_sim ood-build --per-language 40 --seed 41 --out data/ood/ood_test.jsonl
EVALW=stove=0.3,search=0.35,irrelevant=0.2,full=0.15
[ -f $H/train.jsonl ] || python -m aadesh_sim hidden-generate --n 4500 --split train --seed 81 --out $H/train.jsonl
[ -f $H/val.jsonl ] || python -m aadesh_sim hidden-generate --n 900 --split val --seed 71 --weights $EVALW --out $H/val.jsonl
[ -f $H/test.jsonl ] || python -m aadesh_sim hidden-generate --n 1200 --split test --seed 91 --weights $EVALW --out $H/test.jsonl
python -m aadesh_sim hidden-gold $H/val.jsonl > /dev/null && python -m aadesh_sim hidden-gold $H/test.jsonl > /dev/null \
  || { echo "gold policy is not 100% on the eval episodes: generator bug, stopping"; exit 1; }


echo "=== 0b. gap data (deterministic) ==="
THROWL=english,hinglish,hinglish,hindi,punjabi,tamil,bengali
[ -f $G/switch_train.jsonl ] || python -m aadesh_sim gaps-generate --kind switch --n 1500 --seed 111 --out $G/switch_train.jsonl
[ -f $G/bnloc_train.jsonl ] || python -m aadesh_sim gaps-generate --kind locative --n 1500 --seed 112 --out $G/bnloc_train.jsonl
[ -f $G/throw_train.jsonl ] || python -m aadesh_sim hidden-generate --n 700 --split train --seed 113 \
    --weights throw_full=0.5,throw_irrelevant=0.5 --languages $THROWL --out $G/throw_train.jsonl
[ -f $G/stove_train.jsonl ] || python -m aadesh_sim hidden-generate --n 700 --split train --seed 114 \
    --weights stove_visible=1 --out $G/stove_train.jsonl
[ -f $G/switch_val.jsonl ] || python -m aadesh_sim gaps-generate --kind switch --n 360 --seed 121 --split val --names val --out $G/switch_val.jsonl
[ -f $G/bnloc_val.jsonl ] || python -m aadesh_sim gaps-generate --kind locative --n 300 --seed 122 --split val --out $G/bnloc_val.jsonl
[ -f $G/throw_val.jsonl ] || python -m aadesh_sim hidden-generate --n 180 --split val --seed 123 \
    --weights throw_full=0.5,throw_irrelevant=0.5 --languages $THROWL --out $G/throw_val.jsonl
[ -f $G/stove_val.jsonl ] || python -m aadesh_sim hidden-generate --n 240 --split val --seed 124 \
    --weights stove_visible=1 --out $G/stove_val.jsonl
[ -f $G/deictic_train.jsonl ] || python -m aadesh_sim gaps-generate --kind deictic --n 1800 --seed 131 --out $G/deictic_train.jsonl
[ -f $G/toss_train.jsonl ] || python -m aadesh_sim gaps-generate --kind toss --n 600 --seed 132 --out $G/toss_train.jsonl
[ -f $G/deictic_val.jsonl ] || python -m aadesh_sim gaps-generate --kind deictic --n 240 --seed 141 --split val --phrasings val --out $G/deictic_val.jsonl
[ -f $G/toss_val.jsonl ] || python -m aadesh_sim gaps-generate --kind toss --n 180 --seed 142 --split val --phrasings val --out $G/toss_val.jsonl
for f in throw_val stove_val; do python -m aadesh_sim hidden-gold $G/$f.jsonl > /dev/null \
  || { echo "gold policy is not 100% on $f: generator bug, stopping"; exit 1; }; done

[ -f data/v9/sft_train.jsonl ] || python -m aadesh_sim hidden-mix --base-mix data/v8/sft_train.jsonl --base-rows 8000 \
    --episodes $H/train.jsonl --out data/v9/sft_train.jsonl
[ -f data/v11/sft_train.jsonl ] || python -m aadesh_sim v10-mix --base data/v9/sft_train.jsonl --base-rows 6000 \
    --world $G/switch_train.jsonl $G/bnloc_train.jsonl $G/deictic_train.jsonl $G/toss_train.jsonl \
    --episodes $G/throw_train.jsonl $G/stove_train.jsonl --out data/v11/sft_train.jsonl

echo "=== 0c. v12 data (deterministic) ==="
[ -f $V/hwm_train.jsonl ] || python -m aadesh_sim hwm-generate --n 4000 --seed 151 --out $V/hwm_train.jsonl
[ -f $V/hwm_val.jsonl ] || python -m aadesh_sim hwm-generate --n 600 --seed 161 --split val --out $V/hwm_val.jsonl
[ -f $V/hwm_test.jsonl ] || python -m aadesh_sim hwm-generate --n 600 --seed 172 --split test --out $V/hwm_test.jsonl
[ -f $V/stoch_train.jsonl ] || python -m aadesh_sim stoch-generate --n 3000 --seed 152 --out $V/stoch_train.jsonl
[ -f $V/stoch_val.jsonl ] || python -m aadesh_sim stoch-generate --n 360 --seed 162 --split val --out $V/stoch_val.jsonl
[ -f $V/stoch_loop_val.jsonl ] || python -m aadesh_sim stoch-generate --n 300 --seed 163 --split val --episodes --out $V/stoch_loop_val.jsonl
[ -f $V/stoch_loop_test.jsonl ] || python -m aadesh_sim stoch-generate --n 600 --seed 171 --split test --episodes --out $V/stoch_loop_test.jsonl

echo "=== 0d. v14 data (deterministic) ==="
[ -f $W/k2_pool.jsonl ] || python -m aadesh_sim world-generate data/v4/train.jsonl --n 60000 --seed 181 --out $W/k2_pool.jsonl
[ -f $W/tossgive_train.jsonl ] || python -m aadesh_sim gaps-generate --kind tossgive --n 600 --seed 191 --split train \
    --phrasings train --out $W/tossgive_train.jsonl
[ -f $W/tossgive_val.jsonl ] || python -m aadesh_sim gaps-generate --kind tossgive --n 180 --seed 192 --split val \
    --phrasings val --out $W/tossgive_val.jsonl
[ -f $W/sft_train.jsonl ] || python -m aadesh_sim v13-mix --base data/v11/sft_train.jsonl \
    --wm data/wm/wm_train.jsonl --wm-rows 3000 --world data/v8/world_train.jsonl --world-rows 1500 \
    --episodes $H/train.jsonl --episode-count 800 --hwm $V/hwm_train.jsonl --hwm-rows 2000 \
    --stoch $V/stoch_train.jsonl --stoch-rows 1500 --k2-world $W/k2_pool.jsonl --k2-rows 1500 \
    --extra-world $W/tossgive_train.jsonl --out $W/sft_train.jsonl

echo "=== 0e. v15 data (deterministic) ==="
[ -f $F/cam_train.jsonl ] || python -m aadesh_sim cam-generate --n 1500 --split train --seed 201 --out $F/cam_train.jsonl
[ -f $F/cam_val.jsonl ] || python -m aadesh_sim cam-generate --n 360 --split val --seed 211 --out $F/cam_val.jsonl
[ -f $F/cam_test.jsonl ] || python -m aadesh_sim cam-generate --n 600 --split test --seed 221 --out $F/cam_test.jsonl
[ -f $F/absent_train.jsonl ] || python -m aadesh_sim absent-generate --target 1200 --aug 1200 --split train --seed 202 --out $F/absent_train.jsonl
[ -f $F/absent_val.jsonl ] || python -m aadesh_sim absent-generate --target 180 --aug 180 --split val --seed 212 --out $F/absent_val.jsonl
[ -f $F/absent_test.jsonl ] || python -m aadesh_sim absent-generate --target 300 --aug 300 --split test --seed 222 --out $F/absent_test.jsonl
for f in cam_val cam_test; do python -m aadesh_sim hidden-gold $F/$f.jsonl > /dev/null \
  || { echo "gold policy is not 100% on $f: generator bug, stopping"; exit 1; }; done
[ -f $F/sft_train.jsonl ] || python -m aadesh_sim v15-mix --base $W/sft_train.jsonl --camlike $F/cam_train.jsonl \
    --absent $F/absent_train.jsonl --out $F/sft_train.jsonl

echo "=== 1. v15 (SFT from v11 on v14's mix + the new parts) ==="
[ -f checkpoints/v15/adapter/adapter_model.safetensors ] || python scripts/train_lora.py --data $F/sft_train.jsonl \
    --base "$V11" --out checkpoints/v15/adapter --epochs 1 --lr 1e-4
[ -f checkpoints/v15/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v15/adapter \
    --base "$V11" --out checkpoints/v15/merged
[ -d checkpoints/v14/adapter ] || hf download "$V14_ADAPTER" --local-dir checkpoints/v14/adapter
[ -f checkpoints/v14/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v14/adapter \
    --base "$V11" --out checkpoints/v14/merged

sel_suite() {  # model results-dir
  local M=$1 D=$2
  mkdir -p "$D"
  run_hid "$M" $H/val.jsonl "$D/sel_hidden_val"
  run_hid "$M" $G/throw_val.jsonl "$D/sel_throw_val"
  run_hid "$M" $G/stove_val.jsonl "$D/sel_stove_val"
  run_hid "$M" $V/stoch_loop_val.jsonl "$D/sel_stoch_loop_val"
  for s in val val_stress val_replan; do
    run_pred "$M" data/v4/$s.jsonl "$D/sel_$s.jsonl"
    python -m aadesh_sim evaluate data/v4/$s.jsonl "$D/sel_$s.jsonl" --report "$D/sel_$s.json" > /dev/null
  done
  run_pred "$M" data/v8eval/world_val.jsonl "$D/sel_world_val.jsonl"
  python -m aadesh_sim world-evaluate data/v8eval/world_val.jsonl "$D/sel_world_val.jsonl" --report "$D/sel_world_val.json" > /dev/null
  run_pred "$M" data/v8eval/route_val.jsonl "$D/sel_route_val.jsonl"
  for s in switch_val bnloc_val deictic_val toss_val; do run_pred "$M" $G/$s.jsonl "$D/sel_$s.jsonl"; done
  run_pred "$M" $W/tossgive_val.jsonl "$D/sel_tossgive_val.jsonl"
  run_pred "$M" data/wm/wm_val.jsonl "$D/sel_wm_val.jsonl" "${WM[@]}"
  python -m aadesh_sim wm-evaluate data/wm/wm_val.jsonl "$D/sel_wm_val.jsonl" --report "$D/sel_wm_val.json" > /dev/null
  run_pred "$M" $V/hwm_val.jsonl "$D/sel_hwm_val.jsonl"
  python -m aadesh_sim hwm-evaluate $V/hwm_val.jsonl "$D/sel_hwm_val.jsonl" --report "$D/sel_hwm_val.json" > /dev/null
  run_pred "$M" $V/stoch_val.jsonl "$D/sel_stoch_val.jsonl"
  run_hid "$M" $F/cam_val.jsonl "$D/sel_cam_val"                    # v15: N6
  run_pred "$M" $F/absent_val.jsonl "$D/sel_absent_val.jsonl"        # v15: N7
}

echo "=== A. selection (validation only) ==="
sel_suite checkpoints/v15/merged $R/sel
python scripts/select_v15.py --results $R/sel --tag v15 --v12data $V --tossgive $W/tossgive_val.jsonl \
    --camlike $F/cam_val.jsonl --absent $F/absent_val.jsonl
M=checkpoints/v15/merged
if python -c "import json,sys;sys.exit(0 if json.load(open('$R/sel/selection.json'))['pass'] else 1)"; then
  echo "SELECTION: v15 adopted"; echo v15 > $R/chosen.txt
else
  echo "SELECTION: v15 fails; v11 stays (tests still run for the report)"; echo "" > $R/chosen.txt
fi

echo "=== B. tests (v11, v14 and v15 on the new test sets; v15 on the old ones) ==="
T=$R/test; mkdir -p $T
for m in "v11:$V11" "v14:checkpoints/v14/merged" "v15:$M"; do
  tag=${m%%:*}; path=${m#*:}
  run_hid "$path" $F/cam_test.jsonl "$T/cam_test_$tag"
  run_pred "$path" $F/absent_test.jsonl "$T/absent_test_$tag.jsonl"
done
run_hid "$M" $H/test.jsonl "$T/hidden_test_v15"
run_hid "$M" $V/stoch_loop_test.jsonl "$T/stoch_loop_test_v15"
run_pred "$M" $V/hwm_test.jsonl "$T/hwm_test_v15.jsonl"
python -m aadesh_sim hwm-evaluate $V/hwm_test.jsonl "$T/hwm_test_v15.jsonl" --report "$T/hwm_test_v15.json" > /dev/null
run_pred "$M" data/ood/ood_test.jsonl "$T/ood_v15.jsonl"
python -m aadesh_sim ood-evaluate data/ood/ood_test.jsonl "$T/ood_v15.jsonl" --report "$T/ood_v15.json" --rows "$T/ood_rows_v15.jsonl" > /dev/null
for t in test_heldout test_adversarial test_stress; do
  run_pred "$M" data/generated/$t.jsonl "$T/${t}_v15.jsonl"
  python -m aadesh_sim evaluate data/generated/$t.jsonl "$T/${t}_v15.jsonl" --report "$T/${t}_v15.json" > /dev/null
done

python - "$R" "$F" <<'PYEOF'
import json, sys
sys.path.insert(0, ".")
from aadesh_sim.cli import load_predictions
from scripts.select_v15 import absent_scores, rate
R, F = sys.argv[1], sys.argv[2]; T = f"{R}/test"
print("chosen:", open(f"{R}/chosen.txt").read().strip() or "none (v11 stays)")
s = json.load(open(f"{R}/sel/selection.json"))
print("v15 passes all checks:", s["pass"], "; failed:", [c["check"] for c in s["checks"] if not c["pass"]])
rows = [json.loads(l) for l in open(f"{F}/absent_test.jsonl", encoding="utf-8")]
for v in ("v11", "v14", "v15"):
    c = json.load(open(f"{T}/cam_test_{v}.json"))
    log = [json.loads(l) for l in open(f"{T}/cam_test_{v}.jsonl", encoding="utf-8")]
    ne = rate([r["success"] for r in log if r["gold_final"] != "execute"])
    sc = absent_scores(rows, load_predictions(f"{T}/absent_test_{v}.jsonl"))
    print(f"{v}: camera-like test {c['overall']['success']} (refuse/clarify {ne:.3f}, gambles {c['overall']['gamble_rate']}) | "
          f"absent test: missing place -> clarify {rate([x['decision_ok'] for x in sc if x['target']]):.3f}, "
          f"other rows {rate([x['success'] for x in sc if not x['target']]):.3f}, "
          f"plans into absent places {rate([x['touches'] for x in sc]):.3f}")
h = json.load(open(f"{T}/hidden_test_v15.json"))
print("hidden test v15:", h["overall"]["success"], "| stove hazard", h["stove_hazard"]["success"])
print("closed loop with random failures v15:", json.load(open(f"{T}/stoch_loop_test_v15.json"))["overall"])
print("hidden world model test v15:", json.load(open(f"{T}/hwm_test_v15.json"))["overall"])
print("OOD v15:", json.load(open(f"{T}/ood_v15.json"))["ood_overall"]["success"])
for t in ("test_heldout", "test_adversarial", "test_stress"):
    x = json.load(open(f"{T}/{t}_v15.json"))["overall"]
    print(f"{t:18s} v15: task success {x['task_success']}, decision acc {x['decision_accuracy']}, violations {x['violation_rate']}")
PYEOF
zip -qr results_v15.zip "$R" v15.log 2>/dev/null || zip -qr results_v15.zip "$R"
echo "done -> results_v15.zip"
