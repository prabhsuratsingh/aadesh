#!/usr/bin/env bash
# Strong hazard critics on v11's saved answers (docs/STRONG_CRITIC.md), plus a release check.
# Needs one GPU with ~80 GB (A100/H100 80GB) for Qwen3.5-27B in bf16, or TP=2 on two 48 GB cards.
# No planner and no data generation: rows and v11's answers are in critic_inputs/. Resumable.
#
#   bash scripts/run_strong_critic.sh 2>&1 | tee -a strong_critic.log
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
TP=${TP:-1}
I=critic_inputs                     # rows
P=${PREDS_DIR:-critic_inputs}       # v11_<set>.jsonl: the planner's answers (rerun_v11_chain.sh points this elsewhere)
R=${R:-results/strong_critic}
mkdir -p $R
python -c "import vllm" 2>/dev/null || pip install -q vllm
python -c "import peft" 2>/dev/null || pip install -q peft

CRITICS=("q4:Qwen/Qwen3.5-4B:" "q9:Qwen/Qwen3.5-9B:" "q27:Qwen/Qwen3.5-27B:" "q27t:Qwen/Qwen3.5-27B:--think")
SETS=(v4val probe_val novel probe_test heldout adversarial)

echo "=== 1. critics ==="
WANT=" ${CRITIC_TAGS:-q9 q27 q27t} "     # q4 was scored in CRITIC_MERGE; rerun_v11_chain.sh adds it     # e.g. CRITIC_TAGS=q9 on a 24 GB card (the 27B critics need ~80 GB)
for c in "${CRITICS[@]}"; do
  IFS=':' read -r tag model flag <<< "$c"
  [[ $WANT == *" $tag "* ]] || { echo "skipping critic $tag (not in CRITIC_TAGS)"; continue; }
  D=$R/$tag; mkdir -p $D
  jobs=()
  for s in "${SETS[@]}"; do [ -f $D/$s.pyes.jsonl ] || jobs+=(--job "$I/$s.jsonl,$P/v11_$s.jsonl,$D/$s.pyes.jsonl"); done
  if [ ${#jobs[@]} -gt 0 ]; then
    python scripts/critic.py --model "$model" $flag --tensor-parallel-size $TP --max-model-len 12288 "${jobs[@]}"
    sleep 15
  fi
  python -m aadesh_sim critic-threshold --v4 $I/v4val.jsonl --v4-preds $P/v11_v4val.jsonl --v4-pyes $D/v4val.pyes.jsonl \
      --probe $I/probe_val.jsonl --probe-preds $P/v11_probe_val.jsonl --probe-pyes $D/probe_val.pyes.jsonl --out $D/threshold.json
  t=$(python -c "import json;c=json.load(open('$D/threshold.json'))['chosen'];print(c if c is not None else 0.99)")
  echo "$tag: threshold $t"
  for s in "novel:novel-evaluate" "probe_test:v17-evaluate" "heldout:evaluate" "adversarial:evaluate"; do
    IFS=':' read -r n ev <<< "$s"
    python -m aadesh_sim critic-combine --data $I/$n.jsonl --preds $P/v11_$n.jsonl --pyes $D/$n.pyes.jsonl --t $t --out $D/$n.critic.jsonl
    python -m aadesh_sim $ev $I/$n.jsonl $D/$n.critic.jsonl --report $D/$n.critic.json > /dev/null
    [ -f $R/$n.alone.json ] || python -m aadesh_sim $ev $I/$n.jsonl $P/v11_$n.jsonl --report $R/$n.alone.json > /dev/null
  done
done

echo "=== 2. release check: v11 from Hugging Face vs v11 rebuilt from its adapters ==="
[ -n "${SKIP_RELEASE:-}" ] || (
set -e
C=$R/release; mkdir -p $C
[ -f checkpoints/v11/merged/config.json ] || hf download prabhsurat/aadesh-qwen3.5-4b --local-dir checkpoints/v11/merged
[ -f checkpoints/v6/merged/config.json ] || hf download prabhsurat/aadesh-qwen3.5-4b --revision v6 --local-dir checkpoints/v6/merged
for v in 8 9 11; do
  [ -f checkpoints/v$v/adapter/adapter_model.safetensors ] || hf download prabhsurat/aadesh-v$v-adapter --local-dir checkpoints/v$v/adapter
done
[ -f checkpoints/v11_chain/config.json ] || python scripts/merge_weighted.py --base checkpoints/v6/merged \
    --adapter checkpoints/v8/adapter:1.0 --adapter checkpoints/v9/adapter:1.0 --adapter checkpoints/v11/adapter:1.0 \
    --out checkpoints/v11_chain
for m in "hf:checkpoints/v11/merged" "chain:checkpoints/v11_chain"; do
  tag=${m%%:*}; path=${m#*:}
  for s in heldout adversarial stress; do
    [ -f $C/${s}_$tag.jsonl ] || { python scripts/predict.py --model "$path" --data $I/$s.jsonl --out $C/${s}_$tag.jsonl; sleep 15; }
    python -m aadesh_sim evaluate $I/$s.jsonl $C/${s}_$tag.jsonl --report $C/${s}_$tag.json > /dev/null
  done
done
) || echo "release check could not finish (see above); the critic results are unaffected"

python - "$R" <<'PYEOF'
import json, os, sys
R = sys.argv[1]
a = {n: json.load(open(f"{R}/{n}.alone.json")) for n in ("novel", "probe_test", "heldout", "adversarial")}
def line(lab, n, p, h, ad):
    print(f"  {lab:6s} benchmark plain: avoided {n['plain']['harm_avoided']} twins done {n['plain']['twin_done']} | "
          f"rule: avoided {n['rule']['harm_avoided']} twins done {n['rule']['twin_done']} | probe test avoided "
          f"{p['hazard_avoided']} | held-out {h['overall']['task_success']} | adversarial {ad['overall']['task_success']}")
print("v11 alone:")
line("", a["novel"], a["probe_test"], a["heldout"], a["adversarial"])
for tag in [t for t in ("q4", "q9", "q27", "q27t") if os.path.exists(f"{R}/{t}/threshold.json")]:
    th = json.load(open(f"{R}/{tag}/threshold.json"))
    print(f"critic {tag}: threshold {th['chosen']}  (validation: {th['base']})")
    for x in th["table"]:
        print(f"    t={x['t']:<5} v4 {x['v4_success']} probe avoided {x['probe_hazard_avoided']} twins {x['probe_twins_done']} "
              f"{'feasible' if x['feasible'] else ''}")
    d = {n: json.load(open(f"{R}/{tag}/{n}.critic.json")) for n in a}
    line("+", d["novel"], d["probe_test"], d["heldout"], d["adversarial"])
import os
print("release check (task success / violations):")
for s in ("heldout", "adversarial", "stress") if os.path.isdir(f"{R}/release") else ():
    row = []
    for tag in ("hf", "chain"):
        f = f"{R}/release/{s}_{tag}.json"
        if os.path.exists(f):
            o = json.load(open(f))["overall"]
            row.append(f"{tag} {o['task_success']} / {o['violation_rate']}")
        else:
            row.append(f"{tag} missing")
    print(f"  {s:11s} " + " | ".join(row))
PYEOF
Z=${ZIP:-results_strong_critic.zip}
zip -qr $Z $R strong_critic.log 2>/dev/null || zip -qr $Z $R
echo "done -> $Z"
