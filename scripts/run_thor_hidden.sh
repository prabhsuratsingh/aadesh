#!/usr/bin/env bash
# Roadmap step 4c: partly seen tasks in AI2-THOR, "not seen" = not in the robot's camera (thor/hidden3d.py).
# Needs a box created with NVIDIA_DRIVER_CAPABILITIES=all (THOR renders through Vulkan). Resumable.
#
#   bash thor/setup_box.sh
#   bash scripts/run_thor_hidden.sh 2>&1 | tee -a thor_hidden.log
#
# Models: v11 (the release), v13-SFT if V13SFT_ADAPTER is set, and v14 / v15 / v16 if their merged
# checkpoints exist (scripts/train_eval_v15.sh makes both). PER_FAMILY sets the task count.
# Since v15 the tasks say which of our places a room lacks ("absent_places"; build --no-absent for
# the old behaviour), so those are not shown to the model as "unseen".
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
V6=${V6:-prabhsurat/aadesh-qwen3.5-4b}
V11=checkpoints/v11/merged
PER_FAMILY=${PER_FAMILY:-50}
O=results/thor_hidden
H=data/hidden
mkdir -p $O $H

[ -f $V11/config.json ] || hf download "$V6" --local-dir $V11   # main = v11 since 2026-12-23
MODELS=("v11:$V11")
if [ -n "${V13SFT_ADAPTER:-}" ]; then
  [ -d checkpoints/v13sft/adapter ] || hf download "$V13SFT_ADAPTER" --local-dir checkpoints/v13sft/adapter
  [ -f checkpoints/v13sft/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v13sft/adapter \
      --base "$V11" --out checkpoints/v13sft/merged
  MODELS+=("v13sft:checkpoints/v13sft/merged")
fi
WANT=" ${MODELS_WANTED:-v11 v14 v15 v16 v17 v18 v19} "   # v16's box script sets "v11 v15 v16"
for v in v14 v15 v16 v17 v17r v18 v19; do
  [[ $WANT == *" $v "* ]] && [ -f checkpoints/$v/merged/config.json ] && MODELS+=("$v:checkpoints/$v/merged")
done

echo "=== 1. rooms and tasks ==="
python -m thor.run check --cloud
[ -f $O/rooms.json ] || python -m thor.bench rooms --cloud --out $O
EVALW=stove=0.3,search=0.35,irrelevant=0.2,full=0.15
[ -f $H/test.jsonl ] || python -m aadesh_sim hidden-generate --n 1200 --split test --seed 91 --weights $EVALW --out $H/test.jsonl
[ -f $O/tasks_3d.jsonl ] || python -m thor.hidden3d build --episodes $H/test.jsonl --extra 1500 --extra-fixed 12000 --per-family "$PER_FAMILY"

echo "=== 2. labels: the gold policy with the camera ==="
python -m thor.hidden3d run --cloud --policy gold --limit 5          # smoke: a few tasks first
python -m thor.hidden3d run --cloud --policy gold
python -m thor.hidden3d report

echo "=== 3. models in THOR, then the same tasks with the symbolic track's random view ==="
for m in "${MODELS[@]}"; do
  tag=${m%%:*}; path=${m#*:}
  python -m thor.hidden3d run --cloud --policy model --model "$path" --tag "$tag"
  sleep 15
  [ -f $O/symbolic_$tag.jsonl ] || python -m thor.hidden3d symbolic --model "$path" --tag "$tag"
  sleep 15
done
python -m thor.hidden3d report
zip -qr results_thor_hidden.zip $O thor_hidden.log 2>/dev/null || zip -qr results_thor_hidden.zip $O
echo "done -> results_thor_hidden.zip"
