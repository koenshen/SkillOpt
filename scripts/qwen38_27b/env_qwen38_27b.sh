#!/usr/bin/env bash
# GPU 入口：source /data/xuancheng/env_qwen38_27b.sh
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "请用 source 加载此文件。" >&2
    exit 2
fi

qwen38_activate() {
    local root=${QWEN38_ROOT:-/data/xuancheng}
    local conda_root="$root/miniconda3"
    local prefix="$conda_root/envs/qwen38-27b-bf16"
    local compat="$prefix/cuda-compat/usr/local/cuda-12.9/compat"
    local ld_path
    if [[ ! -x "$prefix/bin/vllm" || ! -r "$compat/libcuda.so.1" ]]; then
        echo "27B 环境不完整，请先完成 create_env.sh：$prefix" >&2
        return 1
    fi

    source "$conda_root/etc/profile.d/conda.sh" || return 1
    conda activate "$prefix" || return 1
    export CC="$prefix/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="$prefix/bin/x86_64-conda-linux-gnu-g++"
    ld_path=${LD_LIBRARY_PATH:-}
    if [[ ${ld_path%%:*} != "$compat" ]]; then
        export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    export PYTHONNOUSERSITE=1
    unset PYTHONPATH
    export XDG_CACHE_HOME="$root/cache/qwen38-27b-bf16"
    export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
    export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
    export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
    export HF_HOME="$root/cache/huggingface"
    # Python OpenAI frontend enforces the generation-config output cap.
    export VLLM_USE_RUST_FRONTEND=0
}

qwen38_activate
