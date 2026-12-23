#!/usr/bin/env bash
# Roadmap step 5 (docs/ROBOCASA.md): Aadesh in RoboCasa kitchens with a GR1 humanoid, untrained on
# them. Resumable: rerunning skips what is done.
#
#   bash scripts/setup_robocasa.sh && MUJOCO_GL=egl python -m robocasa_bridge.probe   # first
#   bash scripts/run_robocasa.sh 2>&1 | tee -a robocasa.log
#
# Models: v11 (the release) and v14 (research). Set HF_TOKEN; adapters are merged if missing.
set -euo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl VLLM_WORKER_MULTIPROC_METHOD=spawn
V6=${V6:-prabhsurat/aadesh-qwen3.5-4b}
O=results/robocasa
mkdir -p $O data/hidden

echo "=== 0. models ==="
merge() { [ -f checkpoints/$1/merged/config.json ] || { [ -d checkpoints/$1/adapter ] || hf download prabhsurat/aadesh-$1-adapter --local-dir checkpoints/$1/adapter;
          python scripts/merge_adapter.py --adapter checkpoints/$1/adapter --base "$2" --out checkpoints/$1/merged; }; }
[ -f checkpoints/v11/merged/config.json ] || hf download "$V6" --local-dir checkpoints/v11/merged   # main = v11 since 2026-12-23
merge v14 checkpoints/v11/merged
MODELS=("v11:checkpoints/v11/merged" "v14:checkpoints/v14/merged")

echo "=== 1. kitchens and tasks ==="
[ -f $O/rooms.json ] || python -m robocasa_bridge.bench rooms
EVALW=stove=0.3,search=0.35,irrelevant=0.2,full=0.15
[ -f data/hidden/test.jsonl ] || python -m aadesh_sim hidden-generate --n 1200 --split test --seed 91 --weights $EVALW --out data/hidden/test.jsonl
[ -f $O/rows_full.jsonl ] || python -m robocasa_bridge.bench build

echo "=== 2. gold passes (smoke first) ==="
python -m robocasa_bridge.bench run --track full --policy gold --limit 5
python -m robocasa_bridge.bench run --track full --policy gold
python -m robocasa_bridge.bench run --track hidden --policy gold --limit 5
python -m robocasa_bridge.bench run --track hidden --policy gold
python -m robocasa_bridge.bench report

echo "=== 3. models ==="
for m in "${MODELS[@]}"; do
  tag=${m%%:*}; path=${m#*:}
  python -m robocasa_bridge.bench run --track full --policy model --model "$path" --tag "$tag"; sleep 15
  python -m robocasa_bridge.bench run --track hidden --policy model --model "$path" --tag "$tag"; sleep 15
done
python -m robocasa_bridge.bench report
zip -qr results_robocasa.zip $O robocasa.log 2>/dev/null || zip -qr results_robocasa.zip $O
echo "done -> results_robocasa.zip"
