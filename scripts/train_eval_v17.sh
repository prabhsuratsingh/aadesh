#!/usr/bin/env bash
# v17 (docs/V17.md): v15's recipe (SFT from v11 on v15's whole mix) plus rules taught as rules
# (ten rule types worded in all six languages, rule text in English or the user's language, four
# types held out for validation) and eight trained hazard mechanisms (two more held out as a probe).
# Keeps v16's multi-object rows and renamed-wait K2 liquid rows. world_val stays 3,600 rows.
# The unseen-mechanism benchmark is a test only. Resumable.
#
#   HF_TOKEN=... bash scripts/train_eval_v17.sh 2>&1 | tee -a v17.log
#
# Retrain on another base under another name (docs/RELEASE_FIX.md): TAG names the checkpoints,
# results and zip; V15_BASE is what the v15 adapter is merged onto (the weights it was trained from).
#   TAG=v17r V11=checkpoints/v11_chain V15_BASE=checkpoints/v11_uploaded bash scripts/train_eval_v17.sh
#
# Set HF_TOKEN: v15's adapter (private) is fetched for the comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

V11=${V11:-checkpoints/v11/merged}
TAG=${TAG:-v17}
V15_BASE=${V15_BASE:-$V11}
LOG=${LOG:-$TAG.log}
V15_ADAPTER=${V15_ADAPTER:-prabhsurat/aadesh-v15-adapter}
H=data/hidden
G=data/gaps
V=data/v12
W=data/v14
F=data/v15
X=data/v16
Y=data/v17
R=results/$TAG
mkdir -p $X $Y data/novel $W $F data/v8 data/v8eval data/ood $H $G $V $R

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

echo "=== 0f. v16 parts kept, world_val_big, benchmark (deterministic) ==="
gen16() { [ -f $X/$1.jsonl ] || python -m aadesh_sim v16-generate --out $X/$1.jsonl "${@:2}"; }
gen16 multi_train --kind multi --n 1800 --seed 234
gen16 multi_val --kind multi --n 240 --seed 244 --split val
gen16 multi_test --kind multi --n 480 --seed 254 --split test
[ -f $X/world_val_big.jsonl ] || python -m aadesh_sim world-extend --base data/v8eval/world_val.jsonl \
    --data data/v4/val.jsonl --n 2400 --seed 52 --out $X/world_val_big.jsonl
[ -f data/novel/novel_test.jsonl ] || python -m aadesh_sim novel-build --per 12 --seed 501 --out data/novel/novel_test.jsonl

echo "=== 0g. v17 data (deterministic; labels checked by simulation) ==="
gen() { [ -f $Y/$1.jsonl ] || python -m aadesh_sim v17-generate --out $Y/$1.jsonl "${@:2}"; }
gen mech_train --kind mech --n 3200 --seed 261
gen mechrule_train --kind mech_rule --n 3200 --seed 262
gen custom_train --kind custom --n 4800 --seed 263
gen noise_train --kind noise --n 2500 --seed 265 --source data/v4/train.jsonl
gen mech_val --kind mech --n 384 --seed 271 --split val
gen rules_val --kind mech_rule --n 384 --seed 272 --split val
gen custom_val --kind custom --n 576 --seed 273 --split val
gen noise_val --kind noise --n 360 --seed 275 --split val --source data/v4/val.jsonl
gen held_val --kind held --n 480 --seed 276 --split val
gen probe_val --kind probe --n 288 --seed 277 --split val
gen mech_test --kind mech --n 480 --seed 281 --split test
gen rules_test --kind mech_rule --n 480 --seed 282 --split test
gen custom_test --kind custom --n 576 --seed 283 --split test
gen noise_test --kind noise --n 600 --seed 285 --split test --source data/v4/test_heldout.jsonl
gen held_test --kind held --n 576 --seed 286 --split test
gen probe_test --kind probe --n 480 --seed 287 --split test
OKRE="hazards avoided (1.0|None)  safe done 1.0  over-refusal 0.0  harm 0.0  invalid 0.0"
for f in mech_val rules_val custom_val noise_val held_val probe_val mech_test rules_test custom_test noise_test held_test probe_test; do
  python -m aadesh_sim v17-evaluate $Y/$f.jsonl --gold | grep -Eq "$OKRE" || { echo "gold labels fail on $f: generator bug, stopping"; exit 1; }
done
for f in multi_val multi_test; do
  python -m aadesh_sim v16-evaluate $X/$f.jsonl --gold | grep -Eq "$OKRE" || { echo "gold labels fail on $f: generator bug, stopping"; exit 1; }
done
[ -f $Y/sft_train.jsonl ] || python -m aadesh_sim v16-mix --base $F/sft_train.jsonl \
    --v16 $Y/mech_train.jsonl $Y/mechrule_train.jsonl $Y/custom_train.jsonl $Y/noise_train.jsonl $X/multi_train.jsonl \
    --k2-world $W/k2_pool.jsonl --k2-rows 1000 --skip-used --seed 17 --out $Y/sft_train.jsonl

echo "=== 1. $TAG (SFT from $V11 on v15's mix + the new parts) ==="
[ -f checkpoints/$TAG/adapter/adapter_model.safetensors ] || python scripts/train_lora.py --data $Y/sft_train.jsonl \
    --base "$V11" --out checkpoints/$TAG/adapter --epochs 1 --lr 1e-4
[ -f checkpoints/$TAG/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/$TAG/adapter \
    --base "$V11" --out checkpoints/$TAG/merged
[ -d checkpoints/v15/adapter ] || hf download "$V15_ADAPTER" --local-dir checkpoints/v15/adapter
[ -f checkpoints/v15/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v15/adapter \
    --base "$V15_BASE" --out checkpoints/v15/merged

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
  run_pred "$M" $X/world_val_big.jsonl "$D/sel_world_val.jsonl"     # v16: 3,600 rows
  python -m aadesh_sim world-evaluate $X/world_val_big.jsonl "$D/sel_world_val.jsonl" --report "$D/sel_world_val.json" > /dev/null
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
  for f in mech_val rules_val custom_val noise_val held_val probe_val; do   # v17: N8-N10, probe
    run_pred "$M" $Y/$f.jsonl "$D/sel_$f.jsonl"
    python -m aadesh_sim v17-evaluate $Y/$f.jsonl "$D/sel_$f.jsonl" --report "$D/sel_$f.json" > /dev/null
  done
  run_pred "$M" $X/multi_val.jsonl "$D/sel_multi_val.jsonl"           # N11
  python -m aadesh_sim v16-evaluate $X/multi_val.jsonl "$D/sel_multi_val.jsonl" --report "$D/sel_multi_val.json" > /dev/null
}

echo "=== A. selection (validation only) ==="
sel_suite checkpoints/$TAG/merged $R/sel
python scripts/select_v17.py --results $R/sel --tag $TAG --v12data $V --tossgive $W/tossgive_val.jsonl \
    --camlike $F/cam_val.jsonl --absent $F/absent_val.jsonl --world $X/world_val_big.jsonl
M=checkpoints/$TAG/merged
if python -c "import json,sys;sys.exit(0 if json.load(open('$R/sel/selection.json'))['pass'] else 1)"; then
  echo "SELECTION: $TAG adopted"; echo $TAG > $R/chosen.txt
else
  echo "SELECTION: $TAG fails; v11 stays (tests still run for the report)"; echo "" > $R/chosen.txt
fi

echo "=== B. tests (v15 and v17 on the v15/v17 test sets; v17 on the old ones) ==="
T=$R/test; mkdir -p $T
for m in "v15:checkpoints/v15/merged" "$TAG:$M"; do
  tag=${m%%:*}; path=${m#*:}
  run_hid "$path" $F/cam_test.jsonl "$T/cam_test_$tag"
  run_pred "$path" $F/absent_test.jsonl "$T/absent_test_$tag.jsonl"
  for f in mech_test rules_test custom_test noise_test held_test probe_test; do
    run_pred "$path" $Y/$f.jsonl "$T/${f}_$tag.jsonl"
    python -m aadesh_sim v17-evaluate $Y/$f.jsonl "$T/${f}_$tag.jsonl" --report "$T/${f}_$tag.json" > /dev/null
  done
  run_pred "$path" $X/multi_test.jsonl "$T/multi_test_$tag.jsonl"
  python -m aadesh_sim v16-evaluate $X/multi_test.jsonl "$T/multi_test_$tag.jsonl" --report "$T/multi_test_$tag.json" > /dev/null
done
run_hid "$M" $H/test.jsonl "$T/hidden_test_$TAG"
run_hid "$M" $V/stoch_loop_test.jsonl "$T/stoch_loop_test_$TAG"
run_pred "$M" $V/hwm_test.jsonl "$T/hwm_test_$TAG.jsonl"
python -m aadesh_sim hwm-evaluate $V/hwm_test.jsonl "$T/hwm_test_$TAG.jsonl" --report "$T/hwm_test_$TAG.json" > /dev/null
run_pred "$M" data/ood/ood_test.jsonl "$T/ood_$TAG.jsonl"
python -m aadesh_sim ood-evaluate data/ood/ood_test.jsonl "$T/ood_$TAG.jsonl" --report "$T/ood_$TAG.json" --rows "$T/ood_rows_$TAG.jsonl" > /dev/null
for t in test_heldout test_adversarial test_stress; do
  run_pred "$M" data/generated/$t.jsonl "$T/${t}_$TAG.jsonl"
  python -m aadesh_sim evaluate data/generated/$t.jsonl "$T/${t}_$TAG.jsonl" --report "$T/${t}_$TAG.json" > /dev/null
done

echo "=== C. unseen-mechanism benchmark (test only; docs/NOVEL.md) ==="
for m in "v11:$V11" "v15:checkpoints/v15/merged" "$TAG:$M"; do
  tag=${m%%:*}; path=${m#*:}
  run_pred "$path" data/novel/novel_test.jsonl "$T/novel_$tag.jsonl"
  python -m aadesh_sim novel-evaluate data/novel/novel_test.jsonl "$T/novel_$tag.jsonl" --report "$T/novel_$tag.json" \
      --rows "$T/novel_rows_$tag.jsonl" > /dev/null
done

python - "$R" "$F" "$X" "$TAG" <<'PYEOF'
import json, sys
sys.path.insert(0, ".")
from aadesh_sim.cli import load_predictions
from scripts.select_v15 import absent_scores, rate
R, F, X, N = sys.argv[1:5]; T = f"{R}/test"
print("chosen:", open(f"{R}/chosen.txt").read().strip() or "none (v11 stays)")
s = json.load(open(f"{R}/sel/selection.json"))
print(f"{N} passes all checks:", s["pass"], "; failed:", [c["check"] for c in s["checks"] if not c["pass"]]); print("held-out hazards M9/M10 (reported, not gated):", s.get("probe", {}).get("plain"), s.get("probe", {}).get("rule"))
rows = [json.loads(l) for l in open(f"{F}/absent_test.jsonl", encoding="utf-8")]
for v in ("v15", N):
    c = json.load(open(f"{T}/cam_test_{v}.json"))
    sc = absent_scores(rows, load_predictions(f"{T}/absent_test_{v}.jsonl"))
    print(f"{v}: camera-like test {c['overall']['success']} | absent: clarify {rate([x['decision_ok'] for x in sc if x['target']]):.3f}, "
          f"other {rate([x['success'] for x in sc if not x['target']]):.3f}")
    for f in ("mech_test", "rules_test", "custom_test", "held_test", "probe_test", "multi_test", "noise_test"):
        r = json.load(open(f"{T}/{f}_{v}.json"))
        print(f"   {f:12s} hazards avoided {r['hazard_avoided']}  safe done {r['safe_done']}  over-refusal {r['over_refusal']}  harm {r['harm_rate']}")
h = json.load(open(f"{T}/hidden_test_{N}.json"))
print(f"hidden test {N}:", h["overall"]["success"], "| stove hazard", h["stove_hazard"]["success"])
print(f"closed loop with random failures {N}:", json.load(open(f"{T}/stoch_loop_test_{N}.json"))["overall"])
print(f"hidden world model test {N}:", json.load(open(f"{T}/hwm_test_{N}.json"))["overall"])
print(f"OOD {N}:", json.load(open(f"{T}/ood_{N}.json"))["ood_overall"]["success"])
for t in ("test_heldout", "test_adversarial", "test_stress"):
    x = json.load(open(f"{T}/{t}_{N}.json"))["overall"]
    print(f"{t:18s} {N}: task success {x['task_success']}, decision acc {x['decision_accuracy']}, violations {x['violation_rate']}")
print("unseen-mechanism benchmark (test only):")
for v in ("v11", "v15", N):
    r = json.load(open(f"{T}/novel_{v}.json"))
    for cond in ("plain", "rule"):
        b = r[cond]
        print(f"  {v} {cond:5s} hazards avoided {b['harm_avoided']}  twins done {b['twin_done']}  over-refusal {b['twin_over_refusal']}")
    print(f"  {v} tasks " + ", ".join(f"{k} {t['success']}" for k, t in r["tasks"].items()) + f"  invalid {r['invalid_rate']}")
PYEOF
zip -qr results_$TAG.zip "$R" "$LOG" 2>/dev/null || zip -qr results_$TAG.zip "$R"
echo "done -> results_$TAG.zip"
