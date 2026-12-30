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
# about 10 GB; skipped when the last asset set is already there. `yes` dies of SIGPIPE when the
# download ends, which pipefail would turn into a failure, hence the { ...; }.
[ -d robocasa/models/assets/objects/lightwheel ] || { yes || true; } | python -m robocasa.scripts.download_kitchen_assets
cd ../..
# MuJoCo's headless EGL goes through libglvnd, which only finds NVIDIA's EGL if a vendor file names it.
# Images that mount just part of the driver lack that file, and libglvnd then falls back to Mesa
# ("failed to create dri2 screen"). Point it at libEGL_nvidia, installing that from the driver if needed.
L=/usr/lib/x86_64-linux-gnu
if [ ! -e $L/libEGL_nvidia.so.0 ]; then
  V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  ( cd /tmp && rm -rf NVIDIA-Linux-x86_64-$V NVIDIA-Linux-x86_64-$V.run* \
    && wget -q https://us.download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run \
    && sh NVIDIA-Linux-x86_64-$V.run --extract-only >/dev/null && cd NVIDIA-Linux-x86_64-$V \
    && for f in libEGL_nvidia libnvidia-eglcore libnvidia-glsi libnvidia-tls libnvidia-gpucomp libnvidia-glcore; do
         [ -e $L/$f.so.$V ] || cp $f.so.$V $L/ 2>/dev/null || true
       done \
    && ln -sf libEGL_nvidia.so.$V $L/libEGL_nvidia.so.0 && ldconfig ) || echo "WARNING: could not install libEGL_nvidia"
fi
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || \
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
python - <<'PY'
import mujoco, os
print("MuJoCo", mujoco.__version__, "MUJOCO_GL", os.environ.get("MUJOCO_GL"))
ctx = mujoco.GLContext(64, 64); ctx.make_current(); print("EGL context ok")
PY
echo "setup done. Next: MUJOCO_GL=egl python -m robocasa_bridge.probe"
