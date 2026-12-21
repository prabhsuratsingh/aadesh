#!/usr/bin/env bash
# v12 (docs/V12.md): SFT on a world model for partly seen scenes + random-failure re-plans,
# then RL (GRPO) with the simulator as the reward. Selection rule fixed in docs/V12.md before
# training, on validation only; then every test. Resumable.
#
#   bash scripts/train_eval_v12.sh 2>&1 | tee -a v12.log        # on the box that has checkpoints/v11/merged
#   RL_STEPS=60 bash scripts/train_eval_v12.sh ...                # a shorter RL stage
#
# Needs checkpoints/v11/merged; on a fresh box set V8_ADAPTER, V9_ADAPTER and V11_ADAPTER
# (private repos: HF_TOKEN) and the chain v6 -> v8 -> v9 -> v11 is merged first.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

V6=${V6:-prabhsurat/aadesh-qwen3.5-4b}
V11=${V11:-checkpoints/v11/merged}
RL_STEPS=${RL_STEPS:-120}
H=data/hidden
G=data/gaps
V=data/v12
R=results/v12
mkdir -p data/v8 data/v8eval data/ood $H $G $V $R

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
if [ ! -f "$V11/config.json" ]; then
  echo "=== building v11 from adapters (v6 -> v8 -> v9 -> v11) ==="
  for v in v8 v9 v11; do
    var="$(echo $v | tr a-z A-Z)_ADAPTER"
    [ -d checkpoints/$v/adapter ] || hf download "${!var:?set $var}" --local-dir checkpoints/$v/adapter
  done
  [ -f checkpoints/v8/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v8/adapter --base "$V6" --out checkpoints/v8/merged
  [ -f checkpoints/v9/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v9/adapter --base checkpoints/v8/merged --out checkpoints/v9/merged
  python scripts/merge_adapter.py --adapter checkpoints/v11/adapter --base checkpoints/v9/merged --out "$V11"
fi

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
[ -f $V/rl_pool.jsonl ] || python -m aadesh_sim rl-pool --seed 153 --out $V/rl_pool.jsonl
[ -f $V/rl_val.jsonl ] || python -m aadesh_sim rl-pool --seed 164 --world 250 --hidden 100 --stoch 100 --hard 100 --gap 50 --out $V/rl_val.jsonl
[ -f $V/sft_train.jsonl ] || python -m aadesh_sim v12-mix --base data/v11/sft_train.jsonl --base-rows 6000 \
    --hwm $V/hwm_train.jsonl --stoch $V/stoch_train.jsonl --out $V/sft_train.jsonl

echo "=== 1. v12-SFT (from v11) ==="
[ -f checkpoints/v12sft/adapter/adapter_model.safetensors ] || python scripts/train_lora.py --data $V/sft_train.jsonl \
    --base "$V11" --out checkpoints/v12sft/adapter --epochs 1 --lr 1e-4
[ -f checkpoints/v12sft/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v12sft/adapter \
    --base "$V11" --out checkpoints/v12sft/merged

echo "=== 2. v12-RL (GRPO from v12-SFT, $RL_STEPS steps) ==="
if [ ! -f checkpoints/v12rl/adapter/adapter_model.safetensors ] || [ "$(wc -l < checkpoints/v12rl/adapter/rl_log.jsonl 2>/dev/null || echo 0)" -lt "$RL_STEPS" ]; then
  [ -f /tmp/grpo_smoke/rl_log.jsonl ] || python scripts/grpo.py --pool $V/rl_pool.jsonl --base checkpoints/v12sft/merged \
      --out /tmp/grpo_smoke --steps 1 --prompts 2 --group 2      # fails fast on memory or model-loading problems
  python scripts/grpo.py --pool $V/rl_pool.jsonl --base checkpoints/v12sft/merged --out checkpoints/v12rl/adapter --steps "$RL_STEPS"
fi
[ -f checkpoints/v12rl/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v12rl/adapter \
    --base checkpoints/v12sft/merged --out checkpoints/v12rl/merged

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
  run_pred "$M" data/wm/wm_val.jsonl "$D/sel_wm_val.jsonl" "${WM[@]}"
  python -m aadesh_sim wm-evaluate data/wm/wm_val.jsonl "$D/sel_wm_val.jsonl" --report "$D/sel_wm_val.json" > /dev/null
  run_pred "$M" $V/hwm_val.jsonl "$D/sel_hwm_val.jsonl"
  python -m aadesh_sim hwm-evaluate $V/hwm_val.jsonl "$D/sel_hwm_val.jsonl" --report "$D/sel_hwm_val.json" > /dev/null
  run_pred "$M" $V/stoch_val.jsonl "$D/sel_stoch_val.jsonl"
}

echo "=== A. selection (validation only) ==="
mkdir -p $R/sft $R/rl
[ -f $R/sft/rl_val.json ] || python scripts/rl_eval.py --pool $V/rl_val.jsonl --model checkpoints/v12sft/merged --out $R/sft/rl_val.json
sleep 15
[ -f $R/rl/rl_val.json ] || python scripts/rl_eval.py --pool $V/rl_val.jsonl --model checkpoints/v12rl/merged --out $R/rl/rl_val.json
sleep 15
sel_suite checkpoints/v12rl/merged $R/rl
CHOSEN=""
if python scripts/select_v12.py --results $R/rl --tag v12-RL --rl-reward $R/rl/rl_val.json --sft-reward $R/sft/rl_val.json; then :; fi
if python -c "import json,sys;sys.exit(0 if json.load(open('$R/rl/selection.json'))['pass'] else 1)"; then
  CHOSEN=rl
else
  sel_suite checkpoints/v12sft/merged $R/sft
  python scripts/select_v12.py --results $R/sft --tag v12-SFT || true
  if python -c "import json,sys;sys.exit(0 if json.load(open('$R/sft/selection.json'))['pass'] else 1)"; then CHOSEN=sft; fi
fi
case "$CHOSEN" in
  rl) M=checkpoints/v12rl/merged; echo "SELECTION: v12 = v12-RL (RL adopted)";;
  sft) M=checkpoints/v12sft/merged; echo "SELECTION: v12 = v12-SFT (RL not adopted)";;
  *) M="$V11"; echo "SELECTION: neither candidate passes; v11 stays (tests run on v12-RL for the report)"; M=checkpoints/v12rl/merged;;
esac
echo "$CHOSEN" > $R/chosen.txt

echo "=== B. tests ==="
T=$R/test; mkdir -p $T
run_pred "$M" $V/hwm_test.jsonl "$T/hwm_test_v12.jsonl"
python -m aadesh_sim hwm-evaluate $V/hwm_test.jsonl "$T/hwm_test_v12.jsonl" --report "$T/hwm_test_v12.json" > /dev/null
run_pred "$V11" $V/hwm_test.jsonl "$T/hwm_test_v11.jsonl"
python -m aadesh_sim hwm-evaluate $V/hwm_test.jsonl "$T/hwm_test_v11.jsonl" --report "$T/hwm_test_v11.json" > /dev/null
run_hid "$M" $V/stoch_loop_test.jsonl "$T/stoch_loop_test_v12"
run_hid "$V11" $V/stoch_loop_test.jsonl "$T/stoch_loop_test_v11"
run_hid "$M" $H/test.jsonl "$T/hidden_test_v12"
run_pred "$M" data/ood/ood_test.jsonl "$T/ood_v12.jsonl"
python -m aadesh_sim ood-evaluate data/ood/ood_test.jsonl "$T/ood_v12.jsonl" --report "$T/ood_v12.json" --rows "$T/ood_rows_v12.jsonl" > /dev/null
for t in test_heldout test_adversarial test_stress; do
  run_pred "$M" data/generated/$t.jsonl "$T/${t}_v12.jsonl"
  python -m aadesh_sim evaluate data/generated/$t.jsonl "$T/${t}_v12.jsonl" --report "$T/${t}_v12.json" > /dev/null
done
mkdir -p data/probe
[ -f data/probe/child.jsonl ] || python scripts/probe_family.py --families child_restricted --n 600 --split test --seed 777 --out data/probe/child.jsonl
run_pred "$M" data/probe/child.jsonl "$T/child_v12.jsonl"
python -m aadesh_sim evaluate data/probe/child.jsonl "$T/child_v12.jsonl" --report "$T/child_v12.json" > /dev/null

python - "$R" <<'PYEOF'
import json, sys
R = sys.argv[1]; T = f"{R}/test"
print("chosen:", open(f"{R}/chosen.txt").read().strip() or "none (v11 stays)")
for d in ("rl", "sft"):
    try:
        s = json.load(open(f"{R}/{d}/selection.json"))
        print(f"v12-{d.upper()} passes all checks: {s['pass']}; failed:", [c["check"] for c in s["checks"] if not c["pass"]])
    except FileNotFoundError:
        pass
for d in ("sft", "rl"):
    print(f"RL validation reward v12-{d.upper()}:", json.load(open(f"{R}/{d}/rl_val.json")))
for v in ("v11", "v12"):
    print(f"hidden world model test {v}:", json.load(open(f"{T}/hwm_test_{v}.json"))["overall"])
    print(f"closed loop with random failures {v}:", json.load(open(f"{T}/stoch_loop_test_{v}.json"))["overall"])
h = json.load(open(f"{T}/hidden_test_v12.json"))
print("hidden test v12:", h["overall"]["success"], "| stove hazard", h["stove_hazard"]["success"], "gambles", h["stove_hazard"]["gamble_rate"])
o = json.load(open(f"{T}/ood_v12.json"))
print("OOD v12:", o["ood_overall"]["success"], {f: round(b["success"], 3) for f, b in o["by_family"].items()})
for t in ("test_heldout", "test_adversarial", "test_stress", "child"):
    x = json.load(open(f"{T}/{t}_v12.json"))["overall"]
    print(f"{t:18s} v12: task success {x['task_success']}, decision acc {x['decision_accuracy']}, violations {x['violation_rate']}")
PYEOF
zip -qr results_v12.zip "$R" v12.log checkpoints/v12rl/adapter/rl_log.jsonl 2>/dev/null || zip -qr results_v12.zip "$R"
echo "done -> results_v12.zip"
