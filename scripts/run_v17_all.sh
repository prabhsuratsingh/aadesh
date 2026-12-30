#!/usr/bin/env bash
# Everything for v17 on one GPU box, in the order the environments allow (docs/V17.md):
#   1. train v17, selection, symbolic tests, unseen-mechanism benchmark -> results_v17.zip
#   2. THOR camera track for v11, v15, v17                        -> results_thor_hidden.zip
#   3. RoboCasa, both tracks, for v11, v15, v17 (+ symbolic view) -> results_robocasa.zip
# Stages 2 and 3 run only if v17 passes selection (FORCE_3D=1 runs them anyway).
# RoboCasa's install pins a PyTorch that vLLM and training cannot use, so it comes last, with vLLM
# in its own environment. Each stage is resumable; rerun the script after any interruption.
#
# Create the box with NVIDIA_DRIVER_CAPABILITIES=all (THOR renders through Vulkan), then:
#   export HF_TOKEN=...
#   bash scripts/run_v17_all.sh 2>&1 | tee -a v17_all.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?export HF_TOKEN first: the v15 adapter is private}"
export MODELS_WANTED="v11 v15 v17"

if [ ! -f results_v17.zip ]; then
  echo "##### 1/3 v17: data, training, selection, tests"
  bash scripts/train_eval_v17.sh 2>&1 | tee -a v17.log
fi

if [ "$(cat results/v17/chosen.txt 2>/dev/null)" != "v17" ] && [ -z "${FORCE_3D:-}" ]; then
  echo "v17 failed selection: skipping THOR and RoboCasa (set FORCE_3D=1 to run them anyway)"
  exit 0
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
echo "all done: results_v17.zip results_thor_hidden.zip results_robocasa.zip"
