# SkillOpt · SearchQA 四组训练对照

## 第一部分　合作者运行步骤

请在已安装 `git`、`uv` 和 `tmux` 的 Linux 机器上，使用同一个 Bash 终端按顺序执行。

### 1. 克隆最新 main

```bash
git clone --branch main --single-branch https://github.com/koenshen/SkillOpt.git
cd SkillOpt

REPO="$(pwd -P)"
git rev-parse HEAD
```

### 2. 安装 Python 和依赖

```bash
uv python install 3.11.15
uv venv --python 3.11.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e '.[searchqa]'
```

实际安装版本会在第 5 步保存到本批结果目录。

### 3. 下载并校验 SearchQA 数据

```bash
.venv/bin/python scripts/materialize_searchqa.py
```

下载完成后，复制下面整段。看到 `train: 400 OK`、`val: 200 OK`、`test: 1400 OK` 后继续。

```bash
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path

expected = {
    "train": (400,  "ccbe23adfb616a13df6e407839a8720d5bf5c3a63f8854e290c323f2d890bfcd"),
    "val":   (200,  "ff503ed9e7cf1f8b54823bb8d19cf7eb93678931acd07e09ea687b88a6ff2798"),
    "test":  (1400, "d466de45dd83dc4f3a9e4c3d02f7c63961d86cc66862fb4930e6226ef6f6f0c0"),
}

for split, (count, fingerprint) in expected.items():
    rows = json.loads(Path(f"data/searchqa_split/{split}/items.json").read_text())
    manifest = json.loads(Path(f"data/searchqa_id_split/{split}/items.json").read_text())

    if len(rows) != count or [r["id"] for r in rows] != [r["id"] for r in manifest]:
        raise SystemExit(f"{split}: 题数、ID 或顺序不符")

    data = [{k: r[k] for k in ("id", "question", "context", "answers")} for r in rows]
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise SystemExit(f"{split}: 题面、搜索片段或答案不符")

    print(f"{split}: {count} OK")
PY
```

### 4. 填写你的 LLM API 信息

把前两行替换成你的 API 地址和完整模型 ID。执行后按提示输入 API key。

```bash
export OPENAI_COMPATIBLE_BASE_URL='https://api.siliconflow.cn/v1'
export OPENAI_COMPATIBLE_MODEL='zai-org/GLM-5.3-Flash'
read -rsp 'API key: ' OPENAI_COMPATIBLE_API_KEY; echo
export OPENAI_COMPATIBLE_API_KEY

export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
```

### 5. 启动四组 SearchQA 实验（一次运行开启 4 个独立 tmux 会话）

四组分别为原版、仅温和、温和＋OHEM、温和＋配对随机抽题。每组答题和反思并发均为 24，各跑 40 个训练步，结束后自动评测固定的 1,400 道 test。四组都会使用第 4 步填写的 API。

```bash
REPO="$PWD"
MODEL_DIR="${OPENAI_COMPATIBLE_MODEL//\//-}"
STAMP="$(date +%Y%m%d_%H%M%S)"

mkdir -p "$REPO/outputs"
BATCH_DIR="$(mktemp -d "$REPO/outputs/searchqa_${MODEL_DIR}_${STAMP}_XXXXXX")"
git rev-parse HEAD > "$BATCH_DIR/commit.txt"
uv pip freeze --python "$REPO/.venv/bin/python" > "$BATCH_DIR/environment.txt"

launch_arm() {
  local arm="$1" mode="$2" mild="$3"
  shift 3
  local out="$BATCH_DIR/$arm"
  local session="searchqa-${STAMP}-${BATCH_DIR##*_}-${arm}"
  mkdir "$out" || return 1

  tmux -L "$session" new-session -d -s "$session" -c "$REPO" \
    bash -c 'log=$1; shift; exec "$@" > "$log" 2>&1' \
    _ "$out/run.log" \
    "$REPO/.venv/bin/python" -Bu scripts/train.py \
    --config configs/searchqa/default.yaml --cfg-options \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible model.target_backend=openai_compatible \
    "model.optimizer=$OPENAI_COMPATIBLE_MODEL" "model.target=$OPENAI_COMPATIBLE_MODEL" \
    "env.split_dir=$REPO/data/searchqa_split" "env.out_root=$out" \
    env.workers=24 gradient.analyst_workers=24 env.max_completion_tokens=131072 \
    train.num_epochs=4 train.train_size=400 train.batch_size=40 train.accumulation=1 train.seed=42 \
    "train.sampling_mode=$mode" train.easy_keep_ratio=0.25 \
    "evaluation.selection_early_stop=$mild" evaluation.selection_early_stop_batch=4 \
    evaluation.train_early_stop=false evaluation.eval_test=true \
    "$@" || return 1

  printf '%s\t%s\t%s\n' "$arm" "$session" "$out" | tee -a "$BATCH_DIR/sessions.tsv"
}

launch_arm full    all     false
launch_arm mild    all     true
launch_arm history history true
launch_arm random  random  true "train.sampling_reference=$BATCH_DIR/history"

printf '\n请记住本批结果目录：%s\n' "$BATCH_DIR"
```

等 `full/`、`mild/`、`history/`、`random/` 四组都生成了 `summary.json` 和 `test_eval/results.jsonl` 后，把**包含这四个子目录的整个 `BATCH_DIR`** 压缩成一个包，通过微信发给我。

---

## 第二部分　GLM 四组实验运行记录

本批使用硅基流动的 `zai-org/GLM-5.3-Flash` 同时承担答题和优化。北京时间 **2026-12-10 05:30:57** 在 CPU 启动四组正式实验，批次号为 `20261210_053057`。四组均已通过启动核查，训练进程存活且初始 dev 已收到有效答卷。启动代码为 [`5221e71`](https://github.com/koenshen/SkillOpt/tree/5221e71f6c2ce655d017d3e9c15385714d233570)。

## 本批运行位置

服务器通过 `ssh cpu` 访问。每组使用一个独立的 tmux 会话和同名 socket。表中路径是 CPU 上已核实存在的绝对路径。

| 组别 | dev 验证 | 每步训练取题 | tmux 会话 / socket | CPU 结果目录 |
|---|---|---|---|---|
| 原版 | 完整 | 全量 | `skillopt-searchqa-glm53f-20261210_053057-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_full` |
| 仅温和 | 温和 | 全量 | `skillopt-searchqa-glm53f-20261210_053057-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_mild` |
| 温和＋OHEM | 温和 | 历史错题必选，历史全对题抽 25% | `skillopt-searchqa-glm53f-20261210_053057-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_ohem_q025` |
| 温和＋配对随机 | 温和 | 按 OHEM 本步入选数均匀抽题 | `skillopt-searchqa-glm53f-20261210_053057-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_random_matched_q025` |

## 实验配置

- 数据目录为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`。400 道 train、200 道 dev、1,400 道 test，题目 ID 和顺序已与仓库的固定划分核对。
- 每轮 10 步 × 4 个 epoch，共 40 步。每步原定 40 题，seed 为 42。四组均关闭整段训练早停，训练完成后自动执行固定 test。每组答题和反思的 worker 上限均为 24。
- 温和 dev 验证按历史难度排序，每批 4 题。OHEM 首轮全答，之后保留所有曾有效答错的题及尚无有效记录的题，对本批历次有效作答全对的 `C` 道题均匀抽取 `ceil(0.25 × C)` 道。一次答错即持续必选。配对随机组从同一步原定批次中独立抽取相同数量，配对来源是表中的本批 OHEM 目录。
- 两个角色的 API 输出上限为 131,072，答题调用预算也设为 131,072。各优化器调用沿用原生预算，例如标准 patch 反思请求 16,384。模型沿用网关默认 thinking。

## 复现启动命令

在 Mac 执行 `ssh cpu`，进入 CPU 的 Bash。若当前 shell 尚未导出硅基流动密钥，可先执行以下命令，在无回显的提示中输入。

```bash
read -rsp 'SiliconFlow API key: ' OPENAI_COMPATIBLE_API_KEY
printf '\n'
export OPENAI_COMPATIBLE_API_KEY
```

下面是本批使用的启动命令。每次执行按北京时间生成新的批次号，并在四个新目录中各自保存 stdout/stderr 到 `run.log`。

```bash
set -euo pipefail
umask 077
: "${OPENAI_COMPATIBLE_API_KEY:?export the SiliconFlow API key}"
export OPENAI_COMPATIBLE_API_KEY
export OPENAI_COMPATIBLE_BASE_URL='https://api.siliconflow.cn/v1'
export OPENAI_COMPATIBLE_MODEL='zai-org/GLM-5.3-Flash'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072 TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset OPTIMIZER_OPENAI_COMPATIBLE_API_KEY TARGET_OPENAI_COMPATIBLE_API_KEY
unset OPTIMIZER_OPENAI_COMPATIBLE_MODEL TARGET_OPENAI_COMPATIBLE_MODEL
unset OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL TARGET_OPENAI_COMPATIBLE_BASE_URL
repo=/mnt/sdd3/xuancheng/code/github/SkillOpt
runs=/mnt/sdd3/xuancheng/searchqa-original-runs
cd "$repo"
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
prefix="$runs/skillopt_searchqa_GLM-5.3-Flash_${stamp}"
arms=(full mild ohem_q025 random_matched_q025)
printf 'BATCH=%s CODE=%s\n' "$stamp" "$(git rev-parse HEAD)"
for arm in "${arms[@]}"; do
  name="skillopt-searchqa-glm53f-${stamp}-${arm}"
  [[ ! -e "${prefix}_${arm}" ]] || { echo "Existing output: ${prefix}_${arm}"; exit 1; }
  if tmux -L "$name" has-session -t "$name" 2>/dev/null; then
    echo "Existing session: $name"; exit 1
  fi
done
for arm in "${arms[@]}"; do
  out="${prefix}_${arm}"
  name="skillopt-searchqa-glm53f-${stamp}-${arm}"
  mode=all; mild=true; paired=()
  case "$arm" in
    full) mild=false ;;
    mild) ;;
    ohem_q025) mode=history ;;
    random_matched_q025) mode=random; paired=("train.sampling_reference=${prefix}_ohem_q025") ;;
  esac
  args=("$repo/.venv/bin/python" -Bu scripts/train.py --config configs/searchqa/default.yaml --cfg-options
    model.backend=openai_compatible model.optimizer_backend=openai_compatible model.target_backend=openai_compatible
    "model.optimizer=$OPENAI_COMPATIBLE_MODEL" "model.target=$OPENAI_COMPATIBLE_MODEL"
    "env.split_dir=$repo/data/searchqa_split" "env.out_root=$out" env.limit=0
    "env.workers=$SKILLOPT_WORKERS" "gradient.analyst_workers=$SKILLOPT_WORKERS"
    "env.max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"
    train.num_epochs=4 train.train_size=400 train.batch_size=40 train.accumulation=1 train.seed=42
    "train.sampling_mode=$mode" train.easy_keep_ratio=0.25 "${paired[@]}"
    evaluation.use_gate=true evaluation.eval_test=true evaluation.sel_env_num=0 evaluation.test_env_num=0
    "evaluation.selection_early_stop=$mild" evaluation.selection_early_stop_batch=4 evaluation.train_early_stop=false)
  mkdir -m 700 -- "$out"
  printf -v cmd '%q ' "${args[@]}"
  printf -v log '%q' "$out/run.log"
  tmux -L "$name" -f /dev/null new-session -d -s "$name" -n train -c "$repo" \
    bash -c "set -o pipefail; tmux set-option -w remain-on-exit on && $cmd 2>&1 | tee $log"
  printf '%s\t%s\t%s\n' "$arm" "$name" "$out"
done
```

## 查看进度和结果

在 CPU 上，以原版组为例：

```bash
name=skillopt-searchqa-glm53f-20261210_053057-full
tmux -L "$name" attach-session -t "$name"
```

各组的 `config.json` 保存生效配置，`history.json` 保存已完成训练步和逐步 token，`summary.json` 在收尾后生成。主指标取 dev 选出的 best skill 在 1,400 道 test 上的 EM/F1，逐题结果位于 `test_eval/results.jsonl`。训练＋dev 的成本沿用逐步 `tokens` 口径，包含步内 dev，独立初始评测、收尾评测和 test 另计。

---

## DeepSeek 四组实验运行记录

北京时间 **2026-12-10 15:45:48** 在 CPU 启动四组 SearchQA 实验，批次号为 `20261210_154548`。答题和优化均通过商汤网关调用 `deepseek-v4.1-flash-1017`。启动时四组均已收到有效的初始 dev 答卷。启动代码为 [`46bc5a1`](https://github.com/koenshen/SkillOpt/tree/46bc5a1dfefdcec3835ad127ff4c2cb49cc08e0e)。

逐组对照 GLM 批次 `20261210_053057` 的 `config.json`，四组的差异只有答题模型、优化模型和输出目录。配对随机组的 `sampling_reference` 也随之指向本批 DeepSeek 的 OHEM 目录。

### 本批运行位置

服务器通过 `ssh cpu` 访问。每组使用一个独立的 tmux 会话和同名 socket。表中路径是 CPU 上已核实存在的绝对路径。

| 组别 | dev 验证 | 每步训练取题 | tmux 会话 / socket | CPU 结果目录 |
|---|---|---|---|---|
| 原版 | 完整 | 全量 | `skillopt-searchqa-ds41f1017-20261210_154548-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_20261210_154548_full` |
| 仅温和 | 温和 | 全量 | `skillopt-searchqa-ds41f1017-20261210_154548-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_20261210_154548_mild` |
| 温和＋OHEM | 温和 | 历史错题必选，历史全对题抽 25% | `skillopt-searchqa-ds41f1017-20261210_154548-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_20261210_154548_ohem_q025` |
| 温和＋配对随机 | 温和 | 按 OHEM 本步入选数均匀抽题 | `skillopt-searchqa-ds41f1017-20261210_154548-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_20261210_154548_random_matched_q025` |

### 实验配置

- 数据目录为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`。400 道 train、200 道 dev、1,400 道 test，题目 ID 和顺序已与仓库的固定划分核对。
- 每轮 10 步 × 4 个 epoch，共 40 步。每步原定 40 题，seed 为 42。四组均关闭整段训练早停，训练完成后自动执行固定 test。每组答题和反思的 worker 上限均为 24。
- 温和 dev 验证按历史难度排序，每批 4 题。OHEM 首轮全答，之后保留所有曾有效答错的题及尚无有效记录的题，对本批历次有效作答全对的 `C` 道题均匀抽取 `ceil(0.25 × C)` 道。一次答错即持续必选。配对随机组从同一步原定批次中独立抽取相同数量，配对来源是表中的本批 OHEM 目录。
- 两个角色的 API 输出上限为 131,072，答题调用预算也设为 131,072。各优化器调用沿用原生预算，例如标准 patch 反思请求 16,384。模型沿用网关默认 thinking。

### 复现启动命令

在 Mac 执行 `ssh cpu`，进入 CPU 的 Bash。若当前 shell 尚未导出商汤 API 密钥，可先执行以下命令，在无回显的提示中输入。

```bash
read -rsp 'SenseTime API key: ' OPENAI_COMPATIBLE_API_KEY
printf '\n'
export OPENAI_COMPATIBLE_API_KEY
```

下面是本批使用的启动命令。每次执行按北京时间生成新的批次号，并在四个新目录中各自保存 stdout/stderr 到 `run.log`。

```bash
set -euo pipefail
umask 077
: "${OPENAI_COMPATIBLE_API_KEY:?export the SenseTime API key}"
export OPENAI_COMPATIBLE_API_KEY
export OPENAI_COMPATIBLE_BASE_URL='https://token.sensetime.com/api/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072 TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset OPTIMIZER_OPENAI_COMPATIBLE_API_KEY TARGET_OPENAI_COMPATIBLE_API_KEY
unset OPTIMIZER_OPENAI_COMPATIBLE_MODEL TARGET_OPENAI_COMPATIBLE_MODEL
unset OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL TARGET_OPENAI_COMPATIBLE_BASE_URL
repo=/mnt/sdd3/xuancheng/code/github/SkillOpt
runs=/mnt/sdd3/xuancheng/searchqa-original-runs
cd "$repo"
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
prefix="$runs/skillopt_searchqa_deepseek-v4.1-flash-1017_${stamp}"
arms=(full mild ohem_q025 random_matched_q025)
printf 'BATCH=%s CODE=%s\n' "$stamp" "$(git rev-parse HEAD)"
for arm in "${arms[@]}"; do
  name="skillopt-searchqa-ds41f1017-${stamp}-${arm}"
  [[ ! -e "${prefix}_${arm}" ]] || { echo "Existing output: ${prefix}_${arm}"; exit 1; }
  if tmux -L "$name" has-session -t "$name" 2>/dev/null; then
    echo "Existing session: $name"; exit 1
  fi
done
for arm in "${arms[@]}"; do
  out="${prefix}_${arm}"
  name="skillopt-searchqa-ds41f1017-${stamp}-${arm}"
  mode=all; mild=true; paired=()
  case "$arm" in
    full) mild=false ;;
    mild) ;;
    ohem_q025) mode=history ;;
    random_matched_q025) mode=random; paired=("train.sampling_reference=${prefix}_ohem_q025") ;;
  esac
  args=("$repo/.venv/bin/python" -Bu scripts/train.py --config configs/searchqa/default.yaml --cfg-options
    model.backend=openai_compatible model.optimizer_backend=openai_compatible model.target_backend=openai_compatible
    "model.optimizer=$OPENAI_COMPATIBLE_MODEL" "model.target=$OPENAI_COMPATIBLE_MODEL"
    "env.split_dir=$repo/data/searchqa_split" "env.out_root=$out" env.limit=0
    "env.workers=$SKILLOPT_WORKERS" "gradient.analyst_workers=$SKILLOPT_WORKERS"
    "env.max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"
    train.num_epochs=4 train.train_size=400 train.batch_size=40 train.accumulation=1 train.seed=42
    "train.sampling_mode=$mode" train.easy_keep_ratio=0.25 "${paired[@]}"
    evaluation.use_gate=true evaluation.eval_test=true evaluation.sel_env_num=0 evaluation.test_env_num=0
    "evaluation.selection_early_stop=$mild" evaluation.selection_early_stop_batch=4 evaluation.train_early_stop=false)
  mkdir -m 700 -- "$out"
  printf -v cmd '%q ' "${args[@]}"
  printf -v log '%q' "$out/run.log"
  tmux -L "$name" -f /dev/null new-session -d -s "$name" -n train -c "$repo" \
    bash -c "set -o pipefail; tmux set-option -w remain-on-exit on && $cmd 2>&1 | tee $log"
  printf '%s\t%s\t%s\n' "$arm" "$name" "$out"
done
```

### 查看进度和结果

在 CPU 上，以原版组为例：

```bash
name=skillopt-searchqa-ds41f1017-20261210_154548-full
tmux -L "$name" attach-session -t "$name"
```

各组的 `config.json` 保存生效配置，`history.json` 保存已完成训练步和逐步 token，`summary.json` 在收尾后生成。主指标取 dev 选出的 best skill 在 1,400 道 test 上的 EM/F1，逐题结果位于 `test_eval/results.jsonl`。训练＋dev 的成本沿用逐步 `tokens` 口径，包含步内 dev，独立初始评测、收尾评测和 test 另计。
