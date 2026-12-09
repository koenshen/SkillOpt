#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
python_version=$(cat "$repo/.python-version")
uv_version=0.11.14
tools_dir="$repo/.searchqa-tools/bin"
export PATH="$tools_dir:$PATH"
uv_bin="$tools_dir/uv"
if [[ ! -x "$uv_bin" || "$("$uv_bin" --version | awk '{print $2}')" != "$uv_version" ]]; then
  if command -v uv >/dev/null && [[ "$(uv --version | awk '{print $2}')" == "$uv_version" ]]; then
    uv_bin=$(command -v uv)
  else
    curl --fail --silent --show-error --location "https://astral.sh/uv/$uv_version/install.sh" \
      | UV_UNMANAGED_INSTALL="$repo/.searchqa-tools/bin" sh
  fi
fi

"$uv_bin" python install --no-bin "$python_version"
export UV_PROJECT_ENVIRONMENT="$repo/.venv"
"$uv_bin" sync --locked --managed-python --python "$python_version" --project "$here"

# The official portable builds let a collaborator without sudo start the jobs.
if ! command -v tmux >/dev/null; then
  case "$(uname -s)/$(uname -m)" in
    Linux/x86_64) platform=linux-x86_64; digest=147849ff18b62a8aa3d5d8f75dd07c3f9fdfad529f932236afdec838fc1d15e1 ;;
    Linux/aarch64|Linux/arm64) platform=linux-arm64; digest=f399311b1159705e69839eaf4f6f68c8b8540dc3a8538b87c30dedb9c3c7fc23 ;;
    Darwin/x86_64) platform=macos-x86_64; digest=e7b92e51d9e9610ce80d1c477da1e6ff6a6398ea6b6b4d4ff7b19cf60f594555 ;;
    Darwin/arm64) platform=macos-arm64; digest=ec926bbf28ddf55d0dc7c9791d43e03e251ddab392d763f7fbb38d4b8408d051 ;;
    *) printf '%s\n' 'No portable tmux build for this platform; install tmux and rerun.' >&2; exit 1 ;;
  esac
  mkdir -p "$tools_dir"
  temp_dir=$(mktemp -d "$repo/.searchqa-tools/tmux-install.XXXXXX")
  trap 'rm -rf "$temp_dir"' EXIT
  curl -fsSL --retry 2 "https://github.com/tmux/tmux-builds/releases/download/v3.8/tmux-3.8-$platform.tar.gz" -o "$temp_dir/archive"
  "$repo/.venv/bin/python" - "$temp_dir/archive" "$digest" <<'PY'
import hashlib
from pathlib import Path
import sys

if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    sys.exit("Unexpected SHA-256 for the tmux download")
PY
  tar -xzf "$temp_dir/archive" -C "$temp_dir" tmux
  mv "$temp_dir/tmux" "$tools_dir/tmux"
fi

"$repo/.venv/bin/python" -c 'import sys; print("SearchQA Python:", sys.version.split()[0])'
"$uv_bin" --version
tmux -V
