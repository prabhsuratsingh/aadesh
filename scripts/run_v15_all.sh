#!/usr/bin/env bash
# Everything for v15 on one GPU box, in the order the environments allow (docs/V15.md):
#   1. train v15 and run its selection and symbolic tests        -> results_v15.zip
#   2. THOR camera track for v11, v14, v15                        -> results_thor_hidden.zip
#   3. RoboCasa, both tracks, for v11, v14, v15 (+ symbolic view) -> results_robocasa.zip
# RoboCasa's install pins a PyTorch that vLLM and training cannot use, so it comes last, with vLLM
# in its own environment. Each stage is resumable; rerun the script after any interruption.
#
# Create the box with NVIDIA_DRIVER_CAPABILITIES=all (THOR renders through Vulkan), then:
#   export HF_TOKEN=...
#   bash scripts/run_v15_all.sh 2>&1 | tee -a v15_all.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?export HF_TOKEN first: the v14 adapter is private}"

if [ ! -f results_v15.zip ]; then
  echo "##### 1/3 v15: data, training, selection, tests"
  bash scripts/train_eval_v15.sh 2>&1 | tee -a v15.log
fi

if [ ! -f results_thor_hidden.zip ]; then
  echo "##### 2/3 THOR camera track"
  [ -f .thor_ready ] || { bash thor/setup_box.sh && touch .thor_ready; }
  bash scripts/run_thor_hidden.sh 2>&1 | tee -a thor_hidden.log
fi

if [ ! -f results_robocasa.zip ]; then
  echo "##### 3/3 RoboCasa"
  [ -x "${VLLM_ENV:-/opt/vllm-env}/bin/python" ] || bash scripts/setup_vllm_env.sh
  [ -f .robocasa_ready ] || { bash scripts/setup_robocasa.sh && MUJOCO_GL=egl python -m robocasa_bridge.probe \
                              2>&1 | tee probe.log && touch .robocasa_ready; }
  bash scripts/run_robocasa.sh 2>&1 | tee -a robocasa.log
fi
echo "all done: results_v15.zip results_thor_hidden.zip results_robocasa.zip"
