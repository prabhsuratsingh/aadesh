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
  libvulkan1 vulkan-tools libegl1 libxext6 libgl1 \
  libraqm0 fonts-noto-core ffmpeg pciutils

# Some images ship the NVIDIA driver without the Vulkan ICD file.
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json >/dev/null 2>&1; then
  mkdir -p /usr/share/vulkan/icd.d
  cat > /usr/share/vulkan/icd.d/nvidia_icd.json <<'JSON'
{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}
JSON
  echo "wrote /usr/share/vulkan/icd.d/nvidia_icd.json"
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
