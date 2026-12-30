#!/usr/bin/env bash
# Record Aadesh v15 in AI2-THOR and RoboCasa: per-episode videos, stills, a ~2-minute highlight reel,
# web clips and the paper's two stills. One GPU box made with NVIDIA_DRIVER_CAPABILITIES=all.
#
#   export HF_TOKEN=...          # v15's adapter is private
#   bash scripts/record_demos.sh 2>&1 | tee -a record.log
#
# The episodes come from the measured v15 runs (demo_inputs/, copied from results_thor_hidden.zip and
# results_robocasa.zip): same tasks, rooms, kitchens and seeds. The picker takes episodes v15 solved,
# one per kind (stove hazard, container search, absent object, hot pour, child, stop, ...), spreading
# the six languages. To choose by hand: THOR_IDS=id1,id2 ROBOCASA_IDS=id3,id4. English glosses for the
# title cards: GLOSSES=glosses.json ({"<episode id>": "English translation"}).
#
# One vLLM server (its own environment) serves v15 to both simulators, so neither simulator's
# packages can clash with vLLM's PyTorch. Each stage is resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # vLLM's own environment does not have the repo installed
: "${HF_TOKEN:?export HF_TOKEN first: the v15 adapter is private}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
VLLM_ENV=${VLLM_ENV:-/opt/vllm-env}
PORT=${PORT:-8011}
O=results/recordings
mkdir -p $O results/thor_hidden results/robocasa
for f in demo_inputs/thor_hidden/*; do [ -f results/thor_hidden/$(basename $f) ] || cp $f results/thor_hidden/; done
for f in demo_inputs/robocasa/*; do [ -f results/robocasa/$(basename $f) ] || cp $f results/robocasa/; done
G=${GLOSSES:+--glosses $GLOSSES}

echo "##### 1/5 model server"
[ -x "$VLLM_ENV/bin/python" ] || bash scripts/setup_vllm_env.sh
[ -f checkpoints/v11/merged/config.json ] || "$VLLM_ENV/bin/hf" download prabhsurat/aadesh-qwen3.5-4b --local-dir checkpoints/v11/merged
[ -d checkpoints/v15/adapter ] || "$VLLM_ENV/bin/hf" download prabhsurat/aadesh-v15-adapter --local-dir checkpoints/v15/adapter
[ -f checkpoints/v15/merged/config.json ] || "$VLLM_ENV/bin/python" scripts/merge_adapter.py \
    --adapter checkpoints/v15/adapter --base checkpoints/v11/merged --out checkpoints/v15/merged
if ! curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null; then
  "$VLLM_ENV/bin/python" -m vllm.entrypoints.openai.api_server --model checkpoints/v15/merged --served-model-name aadesh \
      --port $PORT --gpu-memory-utilization 0.45 --max-model-len 8192 --max-num-seqs 16 \
      --limit-mm-per-prompt '{"image": 0, "video": 0}' > $O/vllm.log 2>&1 &
  SERVER=$!
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "vLLM died: see $O/vllm.log"; tail -20 $O/vllm.log; exit 1; }
    sleep 5
  done
fi
echo "vLLM up on port $PORT"

echo "##### 2/5 AI2-THOR"
[ -f .thor_ready ] || { bash thor/setup_box.sh && touch .thor_ready; }
[ -f $O/thor/episodes.json ] || python -m thor.record_hidden --cloud --server http://127.0.0.1:$PORT \
    --pick "${THOR_IDS:-auto}" --n ${N:-8} --out $O/thor $G

echo "##### 3/5 RoboCasa"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
[ -f .robocasa_ready ] || { bash scripts/setup_robocasa.sh && touch .robocasa_ready; }
dpkg -s fonts-noto-core libraqm0 >/dev/null 2>&1 || apt-get install -y -qq fonts-noto-core libraqm0 >/dev/null
[ -f $O/robocasa/episodes.json ] || python -m robocasa_bridge.record --server http://127.0.0.1:$PORT \
    --pick "${ROBOCASA_IDS:-auto}" --n ${N:-8} --out $O/robocasa $G

echo "##### 4/5 reel, web clips, paper stills"
python scripts/make_reel.py --thor $O/thor --robocasa $O/robocasa --out $O

echo "##### 5/5 package"
rm -rf $O/reel_parts
zip -qr recordings.zip $O -x "$O/vllm.log"
echo "done -> recordings.zip (aadesh_reel.mp4, web/, paper/, thor/, robocasa/)"
