#!/usr/bin/env bash
# One-time setup for the RoboCasa test (step 5) on a GPU box. MuJoCo renders through EGL, which needs
# the NVIDIA EGL libraries; thor/setup_box.sh's driver fix installs them when the image lacks them.
set -euo pipefail
cd "$(dirname "$0")/.."
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglib2.0-0 wget git >/dev/null
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p third_party && cd third_party
[ -d robosuite ] || git clone -q https://github.com/ARISE-Initiative/robosuite
[ -d robocasa ] || git clone -q https://github.com/robocasa/robocasa
pip install -q -e robosuite
pip install -q -e robocasa
cd robocasa
python -m robocasa.scripts.setup_macros
yes | python -m robocasa.scripts.download_kitchen_assets   # about 10 GB
cd ../..
python - <<'PY'
import mujoco, os
print("MuJoCo", mujoco.__version__, "MUJOCO_GL", os.environ.get("MUJOCO_GL"))
ctx = mujoco.GLContext(64, 64); ctx.make_current(); print("EGL context ok")
PY
echo "setup done. Next: MUJOCO_GL=egl python -m robocasa_bridge.probe"
