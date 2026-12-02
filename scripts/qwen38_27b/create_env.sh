#!/usr/bin/env bash
# Prepare the Python environment for Qwen3.8-27B on the Ubuntu 20.04 GPU host.
set -euo pipefail

conda_root=/data/xuancheng/miniconda3
prefix="$conda_root/envs/qwen38-27b-bf16"
conda_channel=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pypi_index=https://pypi.tuna.tsinghua.edu.cn/simple
work_cache=/data/xuancheng/cache/qwen38-27b-bf16

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "This environment requires Linux x86_64." >&2
    exit 1
fi
export UV_CACHE_DIR="$work_cache/uv"
export CONDA_PKGS_DIRS="$work_cache/conda-pkgs"
export CONDA_REMOTE_CONNECT_TIMEOUT_SECS=30
export CONDA_REMOTE_READ_TIMEOUT_SECS=120
export TMPDIR="$work_cache/tmp"
mkdir -p -- "$UV_CACHE_DIR" "$TMPDIR"

# Address the target by prefix even if another environment is already active.
conda_action=create
if [[ -f "$prefix/conda-meta/history" ]]; then
    conda_action=install
fi
"$conda_root/bin/conda" "$conda_action" --yes --prefix "$prefix" \
    --override-channels --channel "$conda_channel" \
    python=3.12 pip uv gcc_linux-64=13 gxx_linux-64=13

# Extract only the CUDA user-mode driver libraries to this environment.
# Digest published in NVIDIA's ubuntu2004/x86_64/Packages.gz.
compat_filename=cuda-compat-12-9_575.57.08-0ubuntu1_amd64.deb
compat_url="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/$compat_filename"
compat_sha=0e67e0011b8cb359cecf5d60c3dd7be9c2a69f1b7eb531a4536b83b02173d87a
compat_deb=$(mktemp "$prefix/.cuda-compat-12-9.XXXXXXXX")
trap 'rm -f -- "$compat_deb"' EXIT
curl --fail --location --retry 4 --connect-timeout 30 --output "$compat_deb" "$compat_url"
printf '%s  %s\n' "$compat_sha" "$compat_deb" | sha256sum --check
dpkg-deb --extract "$compat_deb" "$prefix/cuda-compat"
compat_lib="$prefix/cuda-compat/usr/local/cuda-12.9/compat"
test -r "$compat_lib/libcuda.so.1"
test -r "$compat_lib/libnvidia-ptxjitcompiler.so.1"

export PATH="$prefix/bin:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export LD_LIBRARY_PATH="$compat_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC="$prefix/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$prefix/bin/x86_64-conda-linux-gnu-g++"
test -x "$CC" && test -x "$CXX" || { echo "Conda C/C++ compilers missing in $prefix" >&2; exit 1; }
export UV_HTTP_TIMEOUT=300

# The CUDA 12.9 release wheel and PyTorch family wheels require glibc >= 2.28.
# --torch-backend selects the official PyTorch index for the matching CUDA variant.
vllm_wheel=https://wheels.vllm.ai/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl
vllm_sha=9918be806fb2808c406547ff4f9f43870ac6ff28dc4b179291fcf532145bb50b
"$prefix/bin/uv" pip install --python "$prefix/bin/python" \
    --default-index "$pypi_index" --torch-backend cu129 \
    "vllm @ ${vllm_wheel}#sha256=${vllm_sha}" \
    'torch==2.13.0+cu129' 'torchaudio==2.11.0+cu129' 'torchvision==0.28.0+cu129' \
    'transformers==5.16.1'
"$prefix/bin/uv" pip check --python "$prefix/bin/python"
"$prefix/bin/python" - <<'PY'
from importlib.metadata import version

import torch

if torch.version.cuda != "12.9":
    raise SystemExit(f"Expected a CUDA 12.9 torch build, found {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot initialize the CUDA 12.9 driver in this environment.")
print(f"vLLM {version('vllm')}, PyTorch {torch.__version__}, Transformers {version('transformers')}")
PY
echo "Qwen3.8-27B environment ready at $prefix"
