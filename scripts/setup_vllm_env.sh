#!/usr/bin/env bash
# A separate Python environment for vLLM (and model merging), so RoboCasa's pinned packages and
# vLLM's PyTorch never collide. Pass the vLLM version to match the other boxes (default: latest).
set -euo pipefail
ENV=${VLLM_ENV:-/opt/vllm-env}
VER=${1:-}
python3 -m venv "$ENV"
"$ENV/bin/pip" install -q -U pip
"$ENV/bin/pip" install -q "vllm${VER:+==$VER}" peft huggingface_hub
"$ENV/bin/python" -c "import torch, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
