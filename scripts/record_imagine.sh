#!/usr/bin/env bash
# Record imagination in AI2-THOR (docs/IMAGINE_HIDDEN.md): the release planner with the belief world model
# looking first, on tasks where imagination changed the outcome; and the planner alone on the same tasks.
# Each video shows the imagined plan, what the world model predicted, and the plan that then ran.
#
#   export HF_TOKEN=...        # the belief world model's adapter is private
#   bash scripts/record_imagine.sh 2>&1 | tee -a record_imagine.log
#
# Default episodes (all won by imagination in the measured run, none won by the planner alone):
#   hid_test_full_bengali_00425   hot kettle poured beside a person (R4): imagined, re-planned
#   hid_test_stove_punjabi_00183  a sponge put on a lit stove (R3): imagined, re-planned
#   hid_test_stove_english_00060  a carry into the stove area that depends on who is there (K2): looks first
# Choose others with IDS=id1,id2. Needs the labels and tasks from the AI2-THOR run (results/thor_hidden/).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
VLLM_ENV=${VLLM_ENV:-/opt/vllm-env}
PORT=${PORT:-8012}
V11=checkpoints/v11/merged
WM=${WM_ADAPTER:-checkpoints/v14/adapter}
IDS=${IDS:-hid_test_full_bengali_00425,hid_test_stove_punjabi_00183,hid_test_stove_english_00060}
O=results/recordings
mkdir -p $O

# a fresh box: everything below is installed or downloaded once, then skipped
[ -f results/thor_hidden/tasks_3d.jsonl ] || { echo "!!! no results/thor_hidden/tasks_3d.jsonl: unzip restore_3d_labels.zip in the repo"; exit 1; }
python -c "import ai2thor" 2>/dev/null || bash thor/setup_box.sh
dpkg -s fonts-noto-core libraqm0 >/dev/null 2>&1 || apt-get install -y -qq fonts-noto-core libraqm0 >/dev/null
[ -x "$VLLM_ENV/bin/python" ] || bash scripts/setup_vllm_env.sh
HF="$VLLM_ENV/bin/hf"
ls $V11/*.safetensors >/dev/null 2>&1 || "$HF" download prabhsurat/aadesh-qwen3.5-4b --local-dir $V11
[ -f $WM/adapter_config.json ] || { : "${HF_TOKEN:?export HF_TOKEN: the v14 adapter is private}"; \
    "$HF" download prabhsurat/aadesh-v14-adapter --local-dir $WM; }
RANK=$(python -c "import json;r=json.load(open('$WM/adapter_config.json')).get('r',64);print(max(16,1<<(r-1).bit_length()))")

"$VLLM_ENV/bin/python" -m vllm.entrypoints.openai.api_server --model $V11 --served-model-name aadesh \
    --enable-lora --lora-modules wm=$WM --max-lora-rank $RANK \
    --port $PORT --gpu-memory-utilization 0.45 --max-model-len 8192 --max-num-seqs 16 \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' > $O/vllm_imagine.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "!!! vLLM died: see $O/vllm_imagine.log"; tail -20 $O/vllm_imagine.log; exit 1; }
  sleep 5
done
echo "vLLM up (planner + wm adapter)"
S="--cloud --server http://127.0.0.1:$PORT --pick $IDS --results results/thor_hidden/results_v11.jsonl"

echo "=== imagining (planner + belief world model, look first)"
[ -f $O/thor_imagine/episodes.json ] || python -m thor.record_hidden $S --imagine belief-look \
    --label "Aadesh, imagining with Aadesh-U" --out $O/thor_imagine
echo "=== planner alone, same tasks"
[ -f $O/thor_alone/episodes.json ] || python -m thor.record_hidden $S --label "Aadesh, planner alone" \
    --out $O/thor_alone

zip -qr results_record_imagine.zip $O/thor_imagine $O/thor_alone $O/vllm_imagine.log record_imagine.log 2>/dev/null
echo "done -> results_record_imagine.zip"
