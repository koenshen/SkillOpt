# SkillOpt · SearchQA

## 第一部分　合作者按顺序执行（Bash）

**1．克隆最新 main**

```bash
git clone --depth 1 --branch main https://github.com/koenshen/SkillOpt.git SkillOpt-searchqa
cd SkillOpt-searchqa
```

**2．安装 uv 0.11.14、Python 3.11.15、锁定依赖和 tmux**

```bash
bash scripts/searchqa_collab/setup.sh
```

**3．自动准备并校验 SearchQA（400 train / 200 dev / 1,400 test）**

```bash
.venv/bin/python -B scripts/searchqa_collab/data.py
```

**4．输入你的 OpenAI 兼容 API 信息**

```bash
read -rp 'Base URL（含 /v1）: ' OPENAI_COMPATIBLE_BASE_URL
read -rp '完整模型 ID: ' OPENAI_COMPATIBLE_MODEL
read -rsp 'API key: ' OPENAI_COMPATIBLE_API_KEY; printf '\n'
export OPENAI_COMPATIBLE_BASE_URL OPENAI_COMPATIBLE_MODEL OPENAI_COMPATIBLE_API_KEY
```

**5．启动四个独立 tmux（默认正式实验，每组 24 并发）**

```bash
# 仅做小规模验收时，先执行：export SKILLOPT_PROFILE=smoke
BATCH_DIR="$(.venv/bin/python -B scripts/searchqa_collab/run.py start --profile "${SKILLOPT_PROFILE:-full}")" &&
  printf '本批结果目录：%s\n' "$BATCH_DIR"
```

**6．查看本批进度；四组结束后打包，将打印的 .tar.gz 和 .sha256 发回**

```bash
# 重新登录后可直接复制启动时打印的、带本批绝对路径的两条命令。
.venv/bin/python -B scripts/searchqa_collab/run.py status "$BATCH_DIR"
.venv/bin/python -B scripts/searchqa_collab/pack.py "$BATCH_DIR"
```

---

## 第二部分　维护者运行日志

本批使用硅基流动的 `zai-org/GLM-5.3-Flash` 同时承担答题和优化。北京时间 **2026-12-10 05:30:57** 在 CPU 启动四组正式实验，批次号为 `20261210_053057`。四组均已通过启动核查，训练进程存活且初始 dev 已收到有效答卷。启动代码为 [`5221e71`](https://github.com/koenshen/SkillOpt/tree/5221e71f6c2ce655d017d3e9c15385714d233570)。

### 本批运行位置

服务器通过 `ssh cpu` 访问。每组使用一个独立的 tmux 会话和同名 socket。表中路径是 CPU 上已核实存在的绝对路径。

| 组别 | dev 验证 | 每步训练取题 | tmux 会话 / socket | CPU 结果目录 |
|---|---|---|---|---|
| 原版 | 完整 | 全量 | `skillopt-searchqa-glm53f-20261210_053057-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_full` |
| 仅温和 | 温和 | 全量 | `skillopt-searchqa-glm53f-20261210_053057-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_mild` |
| 温和＋OHEM | 温和 | 历史错题必选，历史全对题抽 25% | `skillopt-searchqa-glm53f-20261210_053057-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_ohem_q025` |
| 温和＋配对随机 | 温和 | 按 OHEM 本步入选数均匀抽题 | `skillopt-searchqa-glm53f-20261210_053057-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_random_matched_q025` |

### 实验配置

- 数据目录为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`。400 道 train、200 道 dev、1,400 道 test，题目 ID 和顺序已与仓库的固定划分核对。
- 每轮 10 步 × 4 个 epoch，共 40 步。每步原定 40 题，seed 为 42。四组均关闭整段训练早停，训练完成后自动执行固定 test。每组答题和反思的 worker 上限均为 24。
- 温和 dev 验证按历史难度排序，每批 4 题。OHEM 首轮全答，之后保留所有曾有效答错的题及尚无有效记录的题，对本批历次有效作答全对的 `C` 道题均匀抽取 `ceil(0.25 × C)` 道。一次答错即持续必选。配对随机组从同一步原定批次中独立抽取相同数量，配对来源是表中的本批 OHEM 目录。
- 两个角色的 API 输出上限为 131,072，答题调用预算也设为 131,072。各优化器调用沿用原生预算，例如标准 patch 反思请求 16,384。模型沿用网关默认 thinking。

### 复现启动命令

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

### 查看进度和结果

在 CPU 上，以原版组为例：

```bash
name=skillopt-searchqa-glm53f-20261210_053057-full
tmux -L "$name" attach-session -t "$name"
```

各组的 `config.json` 保存生效配置，`history.json` 保存已完成训练步和逐步 token，`summary.json` 在收尾后生成。主指标取 dev 选出的 best skill 在 1,400 道 test 上的 EM/F1，逐题结果位于 `test_eval/results.jsonl`。训练＋dev 的成本沿用逐步 `tokens` 口径，包含步内 dev，独立初始评测、收尾评测和 test 另计。
