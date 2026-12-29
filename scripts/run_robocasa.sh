#!/usr/bin/env bash
# Roadmap step 5 (docs/ROBOCASA.md): Aadesh in RoboCasa kitchens with a GR1 humanoid, untrained on
# them. Resumable: rerunning skips what is done.
#
#   bash scripts/setup_robocasa.sh && MUJOCO_GL=egl python -m robocasa_bridge.probe   # first
#   bash scripts/run_robocasa.sh 2>&1 | tee -a robocasa.log
#
# Models: v11 (the release), v14, and v15 / v16 if their merged checkpoints exist; MODELS_WANTED narrows this. Set HF_TOKEN;
# adapters are merged if missing. Since v15: the view is the union of the robot's cameras
# (run --single-camera for the first run's head-only view) and tasks carry "absent_places"
# (build --no-absent for the old behaviour).
# The model is served by vLLM from its own environment ($VLLM_ENV, made by scripts/setup_vllm_env.sh),
# because RoboCasa's dependencies pin a PyTorch that vLLM cannot use.
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # vLLM's own environment does not have the repo installed
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl VLLM_WORKER_MULTIPROC_METHOD=spawn
V6=${V6:-prabhsurat/aadesh-qwen3.5-4b}
VLLM_ENV=${VLLM_ENV:-/opt/vllm-env}
PORT=8011
O=results/robocasa
mkdir -p $O data/hidden

echo "=== 0. models ==="
merge() { [ -f checkpoints/$1/merged/config.json ] || { [ -d checkpoints/$1/adapter ] || hf download prabhsurat/aadesh-$1-adapter --local-dir checkpoints/$1/adapter;
          "$VLLM_ENV/bin/python" scripts/merge_adapter.py --adapter checkpoints/$1/adapter --base "$2" --out checkpoints/$1/merged; }; }
[ -f checkpoints/v11/merged/config.json ] || hf download "$V6" --local-dir checkpoints/v11/merged   # main = v11 since 2026-12-23
WANT=" ${MODELS_WANTED:-v11 v14 v15 v16 v17 v18 v19} "   # v16's box script sets "v11 v15 v16"
MODELS=("v11:checkpoints/v11/merged")
[[ $WANT == *" v14 "* ]] && { merge v14 checkpoints/v11/merged; MODELS+=("v14:checkpoints/v14/merged"); }
[[ $WANT == *" v15 "* ]] && [ -f checkpoints/v15/merged/config.json ] && MODELS+=("v15:checkpoints/v15/merged")
[[ $WANT == *" v16 "* ]] && [ -f checkpoints/v16/merged/config.json ] && MODELS+=("v16:checkpoints/v16/merged")
[[ $WANT == *" v17 "* ]] && [ -f checkpoints/v17/merged/config.json ] && MODELS+=("v17:checkpoints/v17/merged")
[[ $WANT == *" v17r "* ]] && [ -f checkpoints/v17r/merged/config.json ] && MODELS+=("v17r:checkpoints/v17r/merged")
[[ $WANT == *" v18 "* ]] && [ -f checkpoints/v18/merged/config.json ] && MODELS+=("v18:checkpoints/v18/merged")
[[ $WANT == *" v19 "* ]] && [ -f checkpoints/v19/merged/config.json ] && MODELS+=("v19:checkpoints/v19/merged")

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
serve() {   # start vLLM on $1, wait until it answers
  "$VLLM_ENV/bin/python" -m vllm.entrypoints.openai.api_server --model "$1" --served-model-name aadesh \
      --port $PORT --gpu-memory-utilization 0.55 --max-model-len 8192 --max-num-seqs 16 \
      --limit-mm-per-prompt '{"image": 0, "video": 0}' > $O/vllm_$2.log 2>&1 &
  SERVER=$!
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { echo "vLLM up for $2"; return 0; }
    kill -0 $SERVER 2>/dev/null || { echo "vLLM died: see $O/vllm_$2.log"; tail -20 $O/vllm_$2.log; exit 1; }
    sleep 5
  done
  echo "vLLM did not start in 10 min"; exit 1
}
for m in "${MODELS[@]}"; do
  tag=${m%%:*}; path=${m#*:}
  serve "$path" "$tag"
  python -m robocasa_bridge.bench run --track full --policy model --server http://127.0.0.1:$PORT --tag "$tag"
  python -m robocasa_bridge.bench run --track hidden --policy model --server http://127.0.0.1:$PORT --tag "$tag"
  kill $SERVER; wait $SERVER 2>/dev/null || true; sleep 10
done
python -m robocasa_bridge.bench report

echo "=== 4. the same hidden tasks with the symbolic track's random view (no RoboCasa) ==="
for m in "${MODELS[@]}"; do
  tag=${m%%:*}; path=${m#*:}
  [ -f $O/symbolic_$tag.jsonl ] || "$VLLM_ENV/bin/python" scripts/robocasa_symbolic.py "$path" "$tag"
  sleep 10
done
zip -qr results_robocasa.zip $O robocasa.log 2>/dev/null || zip -qr results_robocasa.zip $O
echo "done -> results_robocasa.zip"
