# SkillOpt · SearchQA 五组训练对照

## 第一部分　合作者运行步骤

请在已安装 `git`、`uv` 和 `tmux` 的 Linux 机器上，使用同一个 Bash 终端按顺序执行。

### 1. 克隆最新 main

```bash
git clone --branch main --single-branch https://github.com/koenshen/SkillOpt.git
cd SkillOpt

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

### 4. 设置模型、API 和每组并发

按所用服务修改前三个环境变量，再按提示输入 API key。五组共用这套配置，`SKILLOPT_WORKERS` 分别控制每组的答题和反思并发。

```bash
export OPENAI_COMPATIBLE_BASE_URL='https://api.siliconflow.cn/v1'
export OPENAI_COMPATIBLE_MODEL='zai-org/GLM-5.3-Flash'
export SKILLOPT_WORKERS=24
read -rsp 'API key: ' OPENAI_COMPATIBLE_API_KEY; echo
export OPENAI_COMPATIBLE_API_KEY
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
unset OPTIMIZER_OPENAI_COMPATIBLE_API_KEY TARGET_OPENAI_COMPATIBLE_API_KEY
unset OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL TARGET_OPENAI_COMPATIBLE_BASE_URL
unset OPTIMIZER_OPENAI_COMPATIBLE_MODEL TARGET_OPENAI_COMPATIBLE_MODEL
```

### 5. 启动五组 SearchQA 实验（一次运行开启 5 个独立 tmux 会话）

整段复制执行。五组各跑 40 步，训练结束后自动评测固定的 1,400 道 test。

| 结果子目录 | 实验组 | 每步训练取题 |
|---|---|---|
| `full/` | 原版，完整 dev | 全部 40 题 |
| `mild/` | 仅温和 dev 早停 | 全部 40 题 |
| `history/` | 温和＋OHEM | 首轮全量，之后保留曾错题和无有效记录的题，历史全对题抽 25%（向上取整） |
| `random/` | 温和＋配对随机 | 从本步 40 题中随机抽取与同批 OHEM 相同的题数 |
| `fixed_random/` | 温和＋固定 50% 随机 | 从第一轮起，每轮洗牌后每批取前 20 题 |

```bash
REPO="$(pwd -P)"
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
    "env.workers=$SKILLOPT_WORKERS" "gradient.analyst_workers=$SKILLOPT_WORKERS" \
    "env.max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS" \
    train.num_epochs=4 train.train_size=400 train.batch_size=40 train.accumulation=1 train.seed=42 \
    "train.sampling_mode=$mode" train.easy_keep_ratio=0.25 \
    "evaluation.selection_early_stop=$mild" evaluation.selection_early_stop_batch=4 \
    evaluation.train_early_stop=false evaluation.eval_test=true \
    "$@" || return 1

  printf '%s\t%s\t%s\n' "$arm" "$session" "$out" | tee -a "$BATCH_DIR/sessions.tsv"
}

launch_arm full         all          false
launch_arm mild         all          true
launch_arm history      history      true
# 配对随机组每批最多等 OHEM 提供题数 6 小时（默认 30 分钟），与商汤 API 额度重试独立计时。
launch_arm random       random       true "train.sampling_reference=$BATCH_DIR/history" train.sampling_wait_seconds=21600
launch_arm fixed_random fixed_random true train.fixed_keep_ratio=0.5

printf '\n请记住本批结果目录：%s\n' "$BATCH_DIR"
```

启动后记下打印的 `BATCH_DIR`。其中的 `sessions.tsv` 记录各组的 tmux 名和路径，子目录里的 `run.log` 和 `history.json` 记录进度。等五组都生成 `summary.json` 和 `test_eval/results.jsonl` 后，把整个 `BATCH_DIR` 压缩成一个包，通过微信发给我。

---

## 第二部分　实验通用配置与特殊设置

五个方法的实验计划、运行参数和结果统一记录在 [experiments.csv](experiments.csv)。复现时请按对应行的模型、网关、并发和提交版本启动。

表中时间为北京时间，测试分数为百分制。状态为空表示尚未启动，其他空白字段表示暂未获得、无法核实或不适用。比较 token 前请核对各行的 `token_scope` 和 `notes`。

#### 通用配置

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://apicz.boyuerichdata.com/v1"
export OPENAI_COMPATIBLE_API_KEY="<API_KEY>"
export OPENAI_COMPATIBLE_MODEL="<MODEL_NAME>"

export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
```

| 模型 | `MODEL_NAME` |
|---|---|
| DeepSeek | `deepseek-v4.1-flash-1017` |
| GLM | `z-ai/glm-5.3-flash` |

Trace 记录为可选项。使用 `https://apicz.boyuerichdata.com/v1` 作为 `OPENAI_COMPATIBLE_BASE_URL` 时，建议开启 Trace。若要开启，先将 `RESULT_DIR` 设为本组结果目录的绝对路径，再执行下方命令。

```bash
export LLM_TRACE_DIR="$RESULT_DIR/traces"
```

#### Benchmark 特殊设置

| Benchmark | Train / Dev / Test 题数 | 特殊设置 |
|---|---|---|
| SearchQA | 400 / 200 / 1,400 | 无 |
| TriviaQA | 1,600 / 200 / 1,000 | 无 |
| BIRD | 834 / 200 / 500 | SQL 超时统一为 300 秒 |

#### Baseline 特殊设置

SkillOpt 和 SkillCome 的训练参数通过 `--cfg-options` 传入。每次重复实验从 `42`、`43`、`44` 中选一个训练种子，保持数据划分不变。下表以 `43` 为例。

| 方法 | 适用情况 | 参数或操作 |
|---|---|---|
| SkillOpt | 重复实验 | `train.seed=43` |
| SkillOpt | 配对随机 | `train.sampling_reference="$OHEM_DIR" train.sampling_wait_seconds=21600` |
| SkillOpt | BIRD | `env.sql_timeout=300` |
| SkillCome | 重复实验 | `seed=43` |
| SkillCome | 严格 RTS 25% | `sampling_mode=fixed_random fixed_keep_ratio=0.25 fixed_budget=cumulative` |
| SkillCome | BIRD | `sql_timeout=300` |
| SkillGen | 全部实验 | 另设 `EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1/embeddings`、`EMBEDDING_MODEL=BAAI/bge-m3` 和 `EMBEDDING_API_KEY` |
| SkillLens | GLM | `export REASONING_EFFORT=""` |
| SkillLens | DeepSeek | `unset REASONING_EFFORT` |
| SkillGen、SkillLens、EvoSkill | BIRD | `export BIRD_SQL_TIMEOUT=300` |
| SkillGen、SkillLens、EvoSkill | 重复实验 | 保持原版参数，独立运行三次，用 `rep1`、`rep2`、`rep3` 区分 |

#### 其他运行约定

- 每组使用独立的 tmux 会话和结果目录。目录名包含方法、模型、采样策略、seed 或重复编号及时间戳。
- 配对随机组先将 `OHEM_DIR` 设为同模型、同任务、同 seed 的 OHEM 结果目录，每步最多等待 6 小时。
- SkillOpt 和 SkillCome 保持原有训练步数，关闭激进训练早停。其他参数沿用各方法的原版配置。
