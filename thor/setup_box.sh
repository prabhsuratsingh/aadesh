#!/usr/bin/env bash
# One-time setup for running the AI2-THOR demo on a rented GPU box (vast.ai, RunPod, ...).
#
# IMPORTANT: THOR renders with Vulkan. Docker only exposes the GPU's graphics
# libraries when the container is *created* with
#     -e NVIDIA_DRIVER_CAPABILITIES=all
# (vast.ai: put it in the template's "Docker options"; it cannot be added later).
#
#   bash thor/setup_box.sh            # from the repo root
set -euo pipefail

echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-<unset>}"
case "${NVIDIA_DRIVER_CAPABILITIES:-}" in
  *all*|*graphics*) ;;
  *) echo "WARNING: graphics capability missing; Vulkan will fail. Recreate the instance with -e NVIDIA_DRIVER_CAPABILITIES=all";;
esac

apt-get update -q
DEBIAN_FRONTEND=noninteractive apt-get install -y -q \
  libvulkan1 vulkan-tools libegl1 wget libxext6 libgl1 \
  libraqm0 fonts-noto-core ffmpeg pciutils

# Some images mount only the compute half of the NVIDIA driver. Then install the user-space graphics
# libraries of the same version and point Vulkan at the EGL entry (headless; GLX fails without X).
# Worked on a vast.ai RTX 4090, driver 615.71.09 (2026-12-22).
if ! vulkaninfo --summary 2>/dev/null | grep -qi "nvidia"; then
  V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  L=/usr/lib/x86_64-linux-gnu
  ( cd /tmp && rm -rf NVIDIA-Linux-x86_64-$V NVIDIA-Linux-x86_64-$V.run* \
    && wget -q https://us.download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run \
    && sh NVIDIA-Linux-x86_64-$V.run --extract-only >/dev/null && cd NVIDIA-Linux-x86_64-$V \
    && for f in libGLX_nvidia libEGL_nvidia libnvidia-glcore libnvidia-eglcore libnvidia-glsi libnvidia-tls \
                libnvidia-glvkspirv libnvidia-gpucomp libnvidia-rtcore libnvidia-allocator; do
         [ -e $L/$f.so.$V ] || cp $f.so.$V $L/ 2>/dev/null || true   # some are mounted read-only: fine
       done \
    && for g in libnvidia-egl-gbm.so* libnvidia-egl-xcb.so* libnvidia-egl-xlib.so* libnvidia-egl-wayland.so*; do
         [ -e $L/$g ] || cp $g $L/ 2>/dev/null || true
       done \
    && ln -sf libGLX_nvidia.so.$V $L/libGLX_nvidia.so.0 && ln -sf libEGL_nvidia.so.$V $L/libEGL_nvidia.so.0 \
    && mkdir -p /usr/share/vulkan/icd.d \
    && sed 's/libGLX_nvidia.so.0/libEGL_nvidia.so.0/' nvidia_icd.json > /usr/share/vulkan/icd.d/nvidia_icd.json \
    && ldconfig ) || echo "WARNING: could not install the NVIDIA graphics libraries"
fi

if vulkaninfo --summary 2>/dev/null | grep -qi "nvidia"; then
  echo "Vulkan sees the NVIDIA GPU: OK"
else
  echo "WARNING: vulkaninfo does not list an NVIDIA device. THOR's CloudRendering will not start."
  vulkaninfo --summary 2>&1 | tail -5 || true
fi

# ai2thor (via flask) wants a newer blinker than Ubuntu's apt copy, which pip cannot uninstall
pip install -q --ignore-installed blinker
pip install -q -r thor/requirements.txt
pip install -q -e .
echo
echo "Next: python -m thor.run check --cloud   (renders one frame to results/thor/check.png)"
