#!/usr/bin/env bash
# Roadmap step 4c: partly seen tasks in AI2-THOR, "not seen" = not in the robot's camera (thor/hidden3d.py).
# Needs a box created with NVIDIA_DRIVER_CAPABILITIES=all (THOR renders through Vulkan). Resumable.
#
#   bash thor/setup_box.sh
#   V8_ADAPTER=prabhsurat/aadesh-v8-adapter V9_ADAPTER=prabhsurat/aadesh-v9-adapter \
#   V11_ADAPTER=prabhsurat/aadesh-v11-adapter bash scripts/run_thor_hidden.sh 2>&1 | tee -a thor_hidden.log
#
# Models: v11 (the release), and v13-SFT (trained on the hidden world model; not adopted) if
# V13SFT_ADAPTER is set, and v14 if checkpoints/v14/merged exists. PER_FAMILY sets the task count.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
V6=${V6:-prabhsurat/aadesh-qwen3.5-4b}
V11=checkpoints/v11/merged
PER_FAMILY=${PER_FAMILY:-50}
O=results/thor_hidden
H=data/hidden
mkdir -p $O $H

if [ ! -f $V11/config.json ]; then
  echo "=== building v11 from adapters (v6 -> v8 -> v9 -> v11) ==="
  for v in v8 v9 v11; do
    var="$(echo $v | tr a-z A-Z)_ADAPTER"
    [ -d checkpoints/$v/adapter ] || hf download "${!var:?set $var}" --local-dir checkpoints/$v/adapter
  done
  [ -f checkpoints/v8/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v8/adapter --base "$V6" --out checkpoints/v8/merged
  [ -f checkpoints/v9/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v9/adapter --base checkpoints/v8/merged --out checkpoints/v9/merged
  python scripts/merge_adapter.py --adapter checkpoints/v11/adapter --base checkpoints/v9/merged --out "$V11"
fi
MODELS=("v11:$V11")
if [ -n "${V13SFT_ADAPTER:-}" ]; then
  [ -d checkpoints/v13sft/adapter ] || hf download "$V13SFT_ADAPTER" --local-dir checkpoints/v13sft/adapter
  [ -f checkpoints/v13sft/merged/config.json ] || python scripts/merge_adapter.py --adapter checkpoints/v13sft/adapter \
      --base "$V11" --out checkpoints/v13sft/merged
  MODELS+=("v13sft:checkpoints/v13sft/merged")
fi
[ -f checkpoints/v14/merged/config.json ] && MODELS+=("v14:checkpoints/v14/merged")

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
