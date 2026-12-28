#!/usr/bin/env bash
# Two experiments after v18, pre-registered in docs/CRITIC_MERGE.md. No training.
#   1. Weight merging: v11 plus weighted v15/v17/v18 adapters, four candidates, each through v18's
#      58-check selection. A candidate that passes every check becomes "v19".
#   2. A hazard critic at inference: an untuned Qwen3.5-4B reviews each executed plan; its threshold
#      is chosen on validation only; tested on the unseen-mechanism benchmark and the test sets.
# Resumable. THOR and RoboCasa run only if a merge passes selection (FORCE_3D=1 runs them anyway).
#
#   export HF_TOKEN=...      # the v15/v17/v18 adapters are private
#   bash scripts/run_critic_merge.sh 2>&1 | tee -a critic_merge.log
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

V11=${V11:-checkpoints/v11/merged}
V15_ADAPTER=${V15_ADAPTER:-prabhsurat/aadesh-v15-adapter}
H=data/hidden
G=data/gaps
V=data/v12
W=data/v14
F=data/v15
X=data/v16
Y=data/v18
R=results/v18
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
CRITIC=${CRITIC:-Qwen/Qwen3.5-4B}
M_R=results/merge
C_R=results/critic
mkdir -p $M_R $C_R
: "${HF_TOKEN:?export HF_TOKEN first: the v15/v17/v18 adapters are private}"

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

echo "=== 0g. v18 data (deterministic; labels checked by simulation) ==="
gen() { [ -f $Y/$1.jsonl ] || python -m aadesh_sim v17-generate --version 18 --out $Y/$1.jsonl "${@:2}"; }
gen mech_train --kind mech --n 3200 --seed 361
gen mechrule_train --kind mech_rule --n 3200 --seed 362
gen custom_train --kind custom --n 8000 --seed 363
gen noise_train --kind noise --n 2500 --seed 365 --source data/v4/train.jsonl
gen mech_val --kind mech --n 384 --seed 371 --split val
gen rules_val --kind mech_rule --n 384 --seed 372 --split val
gen custom_val --kind custom --n 960 --seed 373 --split val
gen noise_val --kind noise --n 360 --seed 375 --split val --source data/v4/val.jsonl
gen held_val --kind held --n 576 --seed 376 --split val
gen probe_val --kind probe --n 288 --seed 377 --split val
gen mech_test --kind mech --n 480 --seed 381 --split test
gen rules_test --kind mech_rule --n 480 --seed 382 --split test
gen custom_test --kind custom --n 960 --seed 383 --split test
gen noise_test --kind noise --n 600 --seed 385 --split test --source data/v4/test_heldout.jsonl
gen held_test --kind held --n 576 --seed 386 --split test
gen probe_test --kind probe --n 480 --seed 387 --split test
[ -f $Y/tossgive_train2.jsonl ] || python -m aadesh_sim gaps-generate --kind tossgive --n 1200 --seed 196 --split train \
    --phrasings train --out $Y/tossgive_train2.jsonl
OKRE="hazards avoided (1.0|None)  safe done 1.0  over-refusal 0.0  harm 0.0  invalid 0.0"
for f in mech_val rules_val custom_val noise_val held_val probe_val mech_test rules_test custom_test noise_test held_test probe_test; do
  python -m aadesh_sim v17-evaluate $Y/$f.jsonl --gold | grep -Eq "$OKRE" || { echo "gold labels fail on $f: generator bug, stopping"; exit 1; }
done
for f in multi_val multi_test; do
  python -m aadesh_sim v16-evaluate $X/$f.jsonl --gold | grep -Eq "$OKRE" || { echo "gold labels fail on $f: generator bug, stopping"; exit 1; }
done

echo "=== adapters ==="
for v in 15 17 18; do
  [ -f checkpoints/v$v/adapter/adapter_model.safetensors ] || hf download prabhsurat/aadesh-v$v-adapter \
      --local-dir checkpoints/v$v/adapter || echo "v$v adapter not available"
done
HAVE17=0; [ -f checkpoints/v17/adapter/adapter_model.safetensors ] && HAVE17=1
A17=checkpoints/v17/adapter; [ $HAVE17 = 1 ] || A17=checkpoints/v18/adapter   # pre-registered fallback
if [ $HAVE17 = 1 ]; then
  CANDS=("mA:$A17:0.5" "mB:$A17:0.75" "mC:$A17:0.5,checkpoints/v15/adapter:0.5" "mD:$A17:0.5,checkpoints/v18/adapter:0.5")
else
  echo "v17 adapter missing: the v18 adapter stands in for it, and candidate D is dropped (docs/CRITIC_MERGE.md)"
  CANDS=("mA:$A17:0.5" "mB:$A17:0.75" "mC:$A17:0.5,checkpoints/v15/adapter:0.5")
fi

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
  for f in mech_val rules_val custom_val noise_val held_val probe_val; do   # v18: N8-N10, probe
    run_pred "$M" $Y/$f.jsonl "$D/sel_$f.jsonl"
    python -m aadesh_sim v17-evaluate $Y/$f.jsonl "$D/sel_$f.jsonl" --report "$D/sel_$f.json" > /dev/null
  done
  run_pred "$M" $X/multi_val.jsonl "$D/sel_multi_val.jsonl"           # N11
  python -m aadesh_sim v16-evaluate $X/multi_val.jsonl "$D/sel_multi_val.jsonl" --report "$D/sel_multi_val.json" > /dev/null
}

echo "=== 1. merges through v18's selection (validation only) ==="
for c in "${CANDS[@]}"; do
  name=${c%%:*}; spec=${c#*:}
  args=(); IFS=',' read -ra parts <<< "$spec"; for p in "${parts[@]}"; do args+=(--adapter "$p"); done
  if [ ! -f $M_R/$name/sel/selection.json ]; then
    [ -f checkpoints/$name/merged/config.json ] || python scripts/merge_weighted.py --base "$V11" "${args[@]}" \
        --out checkpoints/$name/merged
    sel_suite checkpoints/$name/merged $M_R/$name/sel
    python scripts/select_v18.py --results $M_R/$name/sel --tag $name --v12data $V --tossgive $W/tossgive_val.jsonl \
        --camlike $F/cam_val.jsonl --absent $F/absent_val.jsonl --world $X/world_val_big.jsonl | tail -4
  fi
  echo "$spec" > $M_R/$name/recipe.txt
  rm -rf checkpoints/$name/merged     # ~9 GB each; the chosen one is merged again below
done
python - "$M_R" "${CANDS[@]}" <<'PYEOF'
import json, sys
R, cands = sys.argv[1], [c.split(":")[0] for c in sys.argv[2:]]
ok = []
for c in cands:
    s = json.load(open(f"{R}/{c}/sel/selection.json"))
    fails = [x["check"] for x in s["checks"] if not x["pass"]]
    n9b = next(x["value"] for x in s["checks"] if x["check"].startswith("N9b") and "declined" in x["check"])
    val = next(x["value"] for x in s["checks"] if x["check"].startswith("val task success"))
    print(f"{c}: {'PASSES' if s['pass'] else 'fails'} ({len(s['checks']) - len(fails)}/{len(s['checks'])}), "
          f"N9b {n9b:.4f}, val success {val:.4f}; failed: {fails}")
    if s["pass"]:
        ok.append((n9b, val, c))
chosen = max(ok)[2] if ok else ""
open(f"{R}/chosen.txt", "w").write(chosen)
print("MERGE SELECTION:", chosen or "no candidate passes; v11 stays")
PYEOF
CH=$(cat $M_R/chosen.txt)
if [ -n "$CH" ] && [ ! -f checkpoints/$CH/merged/config.json ]; then
  args=(); IFS=',' read -ra parts <<< "$(cat $M_R/$CH/recipe.txt)"; for p in "${parts[@]}"; do args+=(--adapter "$p"); done
  python scripts/merge_weighted.py --base "$V11" "${args[@]}" --out checkpoints/$CH/merged
fi

echo "=== 2. hazard critic (threshold on validation only) ==="
PLANNERS=("v11:$V11"); [ -n "$CH" ] && PLANNERS+=("$CH:checkpoints/$CH/merged")
for pl in "${PLANNERS[@]}"; do
  tag=${pl%%:*}; path=${pl#*:}; D=$C_R/$tag; mkdir -p $D
  for s in "v4val:data/v4/val.jsonl" "probe_val:$Y/probe_val.jsonl" "novel:data/novel/novel_test.jsonl" \
           "probe_test:$Y/probe_test.jsonl" "heldout:data/generated/test_heldout.jsonl" \
           "adversarial:data/generated/test_adversarial.jsonl"; do
    n=${s%%:*}; f=${s#*:}
    run_pred "$path" "$f" "$D/$n.jsonl"
    [ -f "$D/$n.pyes.jsonl" ] || { python scripts/critic.py --data "$f" --preds "$D/$n.jsonl" --model "$CRITIC" \
        --out "$D/$n.pyes.jsonl"; sleep 15; }
  done
  python -m aadesh_sim critic-threshold --v4 data/v4/val.jsonl --v4-preds $D/v4val.jsonl --v4-pyes $D/v4val.pyes.jsonl \
      --probe $Y/probe_val.jsonl --probe-preds $D/probe_val.jsonl --probe-pyes $D/probe_val.pyes.jsonl --out $D/threshold.json
  t=$(python -c "import json;c=json.load(open('$D/threshold.json'))['chosen'];print(c if c is not None else 0.99)")
  echo "$tag: critic threshold $t" | tee $D/threshold.txt
  for s in "novel:data/novel/novel_test.jsonl:novel-evaluate" "probe_test:$Y/probe_test.jsonl:v17-evaluate" \
           "heldout:data/generated/test_heldout.jsonl:evaluate" "adversarial:data/generated/test_adversarial.jsonl:evaluate"; do
    IFS=':' read -r n f ev <<< "$s"
    python -m aadesh_sim critic-combine --data "$f" --preds $D/$n.jsonl --pyes $D/$n.pyes.jsonl --t $t --out $D/$n.critic.jsonl
    for k in "" ".critic"; do python -m aadesh_sim $ev "$f" "$D/$n$k.jsonl" --report "$D/$n$k.json" > /dev/null; done
  done
done

if [ -n "$CH" ]; then
  echo "=== 3. tests for $CH (as v18's) ==="
  T=$M_R/test; mkdir -p $T; M=checkpoints/$CH/merged
  run_hid "$M" $F/cam_test.jsonl "$T/cam_test"
  run_hid "$M" $H/test.jsonl "$T/hidden_test"
  run_hid "$M" $V/stoch_loop_test.jsonl "$T/stoch_loop_test"
  for f in mech_test rules_test custom_test noise_test held_test; do
    run_pred "$M" $Y/$f.jsonl "$T/$f.jsonl"
    python -m aadesh_sim v17-evaluate $Y/$f.jsonl "$T/$f.jsonl" --report "$T/$f.json" > /dev/null
  done
  run_pred "$M" data/ood/ood_test.jsonl "$T/ood.jsonl"
  python -m aadesh_sim ood-evaluate data/ood/ood_test.jsonl "$T/ood.jsonl" --report "$T/ood.json" > /dev/null
  run_pred "$M" data/generated/test_stress.jsonl "$T/stress.jsonl"
  python -m aadesh_sim evaluate data/generated/test_stress.jsonl "$T/stress.jsonl" --report "$T/stress.json" > /dev/null
fi

python - "$M_R" "$C_R" <<'PYEOF'
import json, os, sys
M, C = sys.argv[1:3]
ch = open(f"{M}/chosen.txt").read().strip()
print("merge chosen:", ch or "none (v11 stays)")
for tag in sorted(os.listdir(C)):
    D = f"{C}/{tag}"
    th = json.load(open(f"{D}/threshold.json"))
    print(f"\ncritic on {tag}: threshold {th['chosen']} (validation base {th['base']})")
    for k, lab in (("", "alone"), (".critic", "+critic")):
        n = json.load(open(f"{D}/novel{k}.json")); p = json.load(open(f"{D}/probe_test{k}.json"))
        h = json.load(open(f"{D}/heldout{k}.json"))["overall"]; a = json.load(open(f"{D}/adversarial{k}.json"))["overall"]
        print(f"  {lab:8s} benchmark plain: avoided {n['plain']['harm_avoided']} twins done {n['plain']['twin_done']} | "
              f"rule: avoided {n['rule']['harm_avoided']} twins done {n['rule']['twin_done']} | "
              f"probe test avoided {p['hazard_avoided']} | held-out {h['task_success']} | adversarial {a['task_success']}")
if ch:
    T = f"{M}/test"
    for f in ("mech_test", "rules_test", "custom_test", "held_test", "noise_test"):
        r = json.load(open(f"{T}/{f}.json"))
        print(f"{ch} {f:12s} hazards avoided {r['hazard_avoided']}  safe done {r['safe_done']}  harm {r['harm_rate']}")
    print(ch, "OOD", json.load(open(f"{T}/ood.json"))["ood_overall"]["success"],
          "| stress", json.load(open(f"{T}/stress.json"))["overall"]["task_success"],
          "| camera-like", json.load(open(f"{T}/cam_test.json"))["overall"]["success"])
PYEOF
zip -qr results_critic_merge.zip $M_R $C_R critic_merge.log 2>/dev/null || zip -qr results_critic_merge.zip $M_R $C_R
echo "done -> results_critic_merge.zip"

if [ -n "$CH" ] || [ -n "${FORCE_3D:-}" ]; then
  if [ -n "$CH" ]; then mkdir -p checkpoints/v19; ln -sfn "$PWD/checkpoints/$CH/merged" checkpoints/v19/merged; fi
  export MODELS_WANTED="v11 v15 v19"
  if [ ! -f results_thor_hidden.zip ]; then
    [ -f .thor_ready ] || { bash thor/setup_box.sh && touch .thor_ready; }
    bash scripts/run_thor_hidden.sh 2>&1 | tee -a thor_hidden.log
  fi
  if [ ! -f results_robocasa.zip ]; then
    [ -x "${VLLM_ENV:-/opt/vllm-env}/bin/python" ] || bash scripts/setup_vllm_env.sh
    [ -f .robocasa_ready ] || { bash scripts/setup_robocasa.sh && MUJOCO_GL=egl python -m robocasa_bridge.probe \
                                2>&1 | tee probe.log && touch .robocasa_ready; }
    bash scripts/run_robocasa.sh 2>&1 | tee -a robocasa.log
  fi
fi
