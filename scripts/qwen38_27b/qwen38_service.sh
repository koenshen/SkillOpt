#!/usr/bin/env bash
# 从 GPU 上的仓库运行。无参数仅显示用法。
set -eo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=${QWEN38_ROOT:-/data/xuancheng}
model_dir="$root/models/Qwen3.8-27B"
model_id=qwen3.8-27b
port=8001
url="http://127.0.0.1:$port/v1"
# /data is a shared FUSE mount. Keep Unix sockets and flock on the local host.
state="${XDG_RUNTIME_DIR:-/tmp}/qwen38-27b-$UID"
log="$root/logs/qwen38-27b.log"
session=qwen38-27b
mux=(tmux -f /dev/null -S "$state/tmux.sock")
target="=$session:"

running() { "${mux[@]}" has-session -t "=$session" 2>/dev/null; }
api() {
    local headers=()
    if [[ -n ${VLLM_API_KEY:-} ]]; then headers=(-H "Authorization: Bearer $VLLM_API_KEY"); fi
    curl --noproxy '*' -fsS --connect-timeout 2 "${headers[@]}" "$@"
}
ready() {
    api --max-time 4 "$url/models" 2>/dev/null |
        python3 -c 'import json,sys; sys.exit(not any(m.get("id") == sys.argv[1] for m in json.load(sys.stdin)["data"]))' "$model_id" 2>/dev/null
}

serve() {
    exec >>"$log" 2>&1
    printf '\n===== %s 启动 %s =====\n' "$(date '+%F %T')" "$model_id"
    source "$script_dir/env_qwen38_27b.sh"
    export CUDA_VISIBLE_DEVICES=0,1
    exec "$CONDA_PREFIX/bin/vllm" serve "$model_dir" \
        --served-model-name "$model_id" --host 0.0.0.0 --port "$port" \
        --tensor-parallel-size 2 --data-parallel-size 1 \
        --dtype bfloat16 --kv-cache-dtype auto --gpu-memory-utilization 0.9 \
        --language-model-only --reasoning-parser qwen3 \
        --max-model-len 262144 --max-num-seqs 2 \
        --override-generation-config '{"max_new_tokens":131072}'
}

preflight() {
    python3 - "$model_dir" "$port" <<'PY'
import json
import socket
import sys
from pathlib import Path

model = Path(sys.argv[1])
try:
    config = json.loads((model / "config.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())
    text = config["text_config"]
    if text.get("dtype", text.get("torch_dtype")) != "bfloat16" or any(
        c.get("quantization_config") for c in (config, text)
    ):
        sys.exit("需要官方 BF16 模型目录：" + str(model))
    weights = set(index["weight_map"].values())
    if not weights:
        sys.exit("模型索引没有权重分片")
    for name in sorted(weights | {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}):
        if not (model / name).is_file() or not (model / name).stat().st_size:
            sys.exit("模型下载不完整：" + str(model / name))
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("0.0.0.0", int(sys.argv[2])))
except (OSError, ValueError, KeyError) as error:
    sys.exit("启动前检查失败：" + str(error))
PY
}

stop_service() {
    if ! running; then echo "27B 服务未运行"; return 0; fi
    # Only the foreground process group of this pane receives Ctrl-C.
    "${mux[@]}" send-keys -t "$target" C-c || return 1
    local deadline=$((SECONDS + 90))
    while running; do
        if (( SECONDS >= deadline )); then
            echo "27B 会话仍在退出，请查看 $log" >&2
            return 1
        fi
        sleep 1
    done
    echo "27B 服务已停止"
}

start_service() {
    if running; then
        if ready; then echo "$model_id 已就绪：$url"; return 0; fi
        echo "27B 会话已存在，接口尚未就绪，请查看 $log" >&2
        return 1
    fi
    preflight
    mkdir -p -- "$(dirname -- "$log")"
    # Pass the executable and its arguments separately; paths may contain spaces.
    "${mux[@]}" new-session -d -s "$session" /bin/bash "$script_dir/qwen38_service.sh" _serve 9>&-
    echo "正在等待 ${model_id}；日志：$log"
    local deadline=$((SECONDS + 900))
    while running; do
        if ready; then echo "$model_id 已就绪：$url"; return 0; fi
        if (( SECONDS >= deadline )); then
            echo "27B 启动超时，正在停止本次会话。" >&2
            stop_service
            return 1
        fi
        sleep 2
    done
    echo "27B 启动失败，请查看 $log" >&2
    return 1
}

case "${1:-}" in
    _serve) serve ;;
    start|stop|restart)
        mkdir -p -m 700 -- "$state"
        [[ ! -L "$state" && -O "$state" ]] || { echo "无效的运行目录：$state" >&2; exit 1; }
        exec 9>"$state/manager.lock"
        flock -n 9 || { echo "已有 27B 启停操作正在进行。" >&2; exit 1; }
        case "$1" in
            start) start_service ;;
            stop) stop_service ;;
            restart) stop_service && start_service ;;
        esac ;;
    status)
        if ! running; then echo "27B 服务未运行"; exit 3; fi
        if ready; then echo "$model_id 已就绪：$url"; else echo "27B 会话存在，接口尚未就绪"; exit 1; fi ;;
    test)
        running && ready || { echo "$model_id 未就绪" >&2; exit 1; }
        api --max-time 120 "$url/chat/completions" -H 'Content-Type: application/json' \
            -d "{\"model\":\"$model_id\",\"messages\":[{\"role\":\"user\",\"content\":\"回复 OK\"}],\"max_tokens\":32,\"chat_template_kwargs\":{\"enable_thinking\":false}}" |
            python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' ;;
    *) echo "用法：bash qwen38_service.sh {start|stop|restart|status|test}"
       [[ -z ${1:-} || $1 == --help || $1 == -h ]] || exit 2 ;;
esac
