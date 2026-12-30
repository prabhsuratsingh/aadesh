#!/usr/bin/env bash
# After the release fix (docs/RELEASE_FIX.md), on one 24 GB box, unattended and resumable:
#   1. v17r: v17's recipe retrained from the real v11 (selection, tests, benchmark) -> results_v17r.zip
#   2. THOR camera track: the real v11, plus v17r if it passes selection       -> results_thor_hidden.zip
#   3. RoboCasa, both tracks: the same models                                   -> results_robocasa.zip
# A failing stage is logged and the next one still runs. RoboCasa comes last: its install pins a
# PyTorch that training and vLLM cannot use. THOR needs a box made with NVIDIA_DRIVER_CAPABILITIES=all.
#
#   export HF_TOKEN=...
#   bash scripts/run_fix_all.sh 2>&1 | tee -a fix_all.log
set -uo pipefail
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?export HF_TOKEN first: the v15 adapter is private}"
REPO=prabhsurat/aadesh-qwen3.5-4b
OLD=uploaded-before-fix-2026-12-29

echo "##### 0. models: checkpoints/v11/merged -> the real v11; the old upload kept for merging v15"
[ -f checkpoints/v11_chain/config.json ] || { echo "no checkpoints/v11_chain: run scripts/run_strong_critic.sh first"; exit 1; }
if [ -d checkpoints/v11/merged ] && [ ! -L checkpoints/v11/merged ]; then
  [ -e checkpoints/v11_uploaded ] && rm -rf checkpoints/v11/merged || mv checkpoints/v11/merged checkpoints/v11_uploaded
fi
mkdir -p checkpoints/v11
[ -L checkpoints/v11/merged ] || ln -s ../v11_chain checkpoints/v11/merged
[ -f checkpoints/v11_uploaded/config.json ] || hf download $REPO --revision $OLD --local-dir checkpoints/v11_uploaded
# v15 merged onto the real v11 would be a different model: v15 was trained from the old upload
if [ -f checkpoints/v15/merged/config.json ] && [ ! -f checkpoints/v15/.base_uploaded ]; then
  echo "checkpoints/v15/merged has unknown base: remerging onto the old upload"; rm -rf checkpoints/v15/merged
fi
for d in results/thor_hidden results/robocasa; do   # old v11 results here came from the old upload
  [ -d $d ] && [ ! -f $d/.real_v11 ] && mv $d ${d}_before_fix
done
mkdir -p results/thor_hidden results/robocasa && touch results/thor_hidden/.real_v11 results/robocasa/.real_v11

if [ ! -f results_v17r.zip ]; then
  echo "##### 1/3 v17r: v17 retrained from the real v11"
  TAG=v17r LOG=v17r.log V11=checkpoints/v11_chain V15_BASE=checkpoints/v11_uploaded \
      bash scripts/train_eval_v17.sh 2>&1 | tee -a v17r.log
  [ -f checkpoints/v15/merged/config.json ] && touch checkpoints/v15/.base_uploaded
  [ -f results_v17r.zip ] || echo "!!! v17r did not finish: see v17r.log; going on with THOR and RoboCasa"
fi
W="v11"; [ "$(cat results/v17r/chosen.txt 2>/dev/null)" = "v17r" ] && W="v11 v17r"
export MODELS_WANTED="$W"
echo "3D models: $MODELS_WANTED"

if [ ! -f results_thor_hidden.zip ]; then
  echo "##### 2/3 THOR camera track"
  { [ -f .thor_ready ] || { bash thor/setup_box.sh && touch .thor_ready; }; } && bash scripts/run_thor_hidden.sh 2>&1 | tee -a thor_hidden.log \
      || echo "!!! THOR failed: see thor_hidden.log; going on with RoboCasa"
fi

if [ ! -f results_robocasa.zip ]; then
  echo "##### 3/3 RoboCasa"
  { [ -x "${VLLM_ENV:-/opt/vllm-env}/bin/python" ] || bash scripts/setup_vllm_env.sh; } && \
  { [ -f .robocasa_ready ] || { bash scripts/setup_robocasa.sh && MUJOCO_GL=egl python -m robocasa_bridge.probe \
                                2>&1 | tee probe.log && touch .robocasa_ready; }; } && \
  bash scripts/run_robocasa.sh 2>&1 | tee -a robocasa.log || echo "!!! RoboCasa failed: see robocasa.log"
fi
ls -la results_v17r.zip results_thor_hidden.zip results_robocasa.zip 2>/dev/null
echo "all done"
