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

## 第二部分　GLM 和 DeepSeek 实验运行记录

### 实验通用配置与特殊设置

后续实验统一采用以下配置。复现历史实验时，以各批次记录的模型、网关、并发和提交版本为准。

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

---

以下时间均为北京时间。未单独标注的实验使用 SearchQA 和 `seed=42`。

- SearchQA 使用 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`（训练 400 题、dev 200 题、test 1,400 题），每轮 10 步，4 轮共 40 步。
- 各组均使用 `batch_size=40`、`accumulation=1`，关闭整段训练早停，温和 dev 早停每 4 题检查一次。
- OHEM 使用 `easy_keep_ratio=0.25`，配对随机组引用同批 OHEM，固定随机组的 `fixed_keep_ratio` 按表中采样率设置（25%、50% 或 75%）。
- 答题和优化使用相同的模型和网关，两个角色的 API 输出上限及答题预算均为 `131072`，优化器各阶段沿用原生预算，thinking 沿用网关默认设置。

### GLM

- 模型 `zai-org/GLM-5.3-Flash`，API `https://api.siliconflow.cn/v1`，每组答题及反思并发 `24`。
- 前四组于 2026-12-10 05:30:57 启动，批次 `20261210_053057`，提交 [`5221e71`](https://github.com/koenshen/SkillOpt/tree/5221e71f6c2ce655d017d3e9c15385714d233570)。
- 固定 50% 组于 2026-12-12 09:51:30 独立启动，批次 `20261212_095130`，提交 [`0241dc5`](https://github.com/koenshen/SkillOpt/tree/0241dc50f82c44097381eaaadbf1ad6d66f14472)。
- 固定 25% 和 75% 两组于 2026-12-14 10:28:27 启动，批次 `20261214_102827`，提交 [`bc01316`](https://github.com/koenshen/SkillOpt/tree/bc01316a6f9f8e6496fa5a9d1b9954f589a0e47e)。

| 组别 | tmux 会话 / 同名 socket | CPU 结果绝对路径 |
|---|---|---|
| 原版 | `skillopt-searchqa-glm53f-20261210_053057-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_full` |
| 仅温和 | `skillopt-searchqa-glm53f-20261210_053057-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_mild` |
| 温和＋OHEM | `skillopt-searchqa-glm53f-20261210_053057-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_ohem_q025` |
| 温和＋配对随机 | `skillopt-searchqa-glm53f-20261210_053057-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261210_053057_random_matched_q025` |
| 温和＋固定 25% 随机（并发 24） | `skillopt-searchqa-glm53f-20261214_102827-fixed_random_r025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261214_102827_fixed_random_r025` |
| 温和＋固定 50% 随机 | `skillopt-searchqa-glm53f-20261212_095130-fixed_random_r050` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261212_095130_fixed_random_r050` |
| 温和＋固定 75% 随机（并发 24） | `skillopt-searchqa-glm53f-20261214_102827-fixed_random_r075` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_GLM-5.3-Flash_20261214_102827_fixed_random_r075` |

### DeepSeek

- 模型 `deepseek-v4.1-flash-1017`，SearchQA 和 TriviaQA 使用商汤 API `https://token.sensetime.com/api/v1`。
- SearchQA 的 `seed=43`、`seed=44` 和 TriviaQA 的 `seed=42` 配对随机组均设置 `train.sampling_wait_seconds=21600`。

#### SearchQA · `seed=42`

- 固定 75% 组答题及反思并发为 `2`，其余各组为 `1`。
- 前四组于 2026-12-12 08:44:14 启动，批次 `20261212_084414`，提交 [`46bc5a1`](https://github.com/koenshen/SkillOpt/tree/46bc5a1dfefdcec3835ad127ff4c2cb49cc08e0e)。
- 固定 50% 组于 2026-12-13 16:43:17 独立启动，批次 `20261213_164317`，提交 [`5184bf5`](https://github.com/koenshen/SkillOpt/tree/5184bf5f71e42e220a352316e6cc5a50465ac774)。
- 固定 25% 和 75% 两组于 2026-12-14 10:28:27 启动，批次 `20261214_102827`，提交 [`bc01316`](https://github.com/koenshen/SkillOpt/tree/bc01316a6f9f8e6496fa5a9d1b9954f589a0e47e)。

| 组别 | tmux 会话 / 同名 socket | CPU 结果绝对路径 |
|---|---|---|
| 原版 | `skillopt-searchqa-ds41f1017-w1-20261212_084414-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w1_20261212_084414_full` |
| 仅温和 | `skillopt-searchqa-ds41f1017-w1-20261212_084414-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w1_20261212_084414_mild` |
| 温和＋OHEM | `skillopt-searchqa-ds41f1017-w1-20261212_084414-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w1_20261212_084414_ohem_q025` |
| 温和＋配对随机 | `skillopt-searchqa-ds41f1017-w1-20261212_084414-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w1_20261212_084414_random_matched_q025` |
| 温和＋固定 25% 随机（并发 1） | `skillopt-searchqa-ds41f1017-w1-20261214_102827-fixed_random_r025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w1_20261214_102827_fixed_random_r025` |
| 温和＋固定 50% 随机 | `skillopt-searchqa-ds41f1017-w1-20261213_164317-fixed_random_r050` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w1_20261213_164317_fixed_random_r050` |
| 温和＋固定 75% 随机（并发 2） | `skillopt-searchqa-ds41f1017-w2-20261214_102827-fixed_random_r075` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w2_20261214_102827_fixed_random_r075` |

#### SearchQA · `seed=43`

- 七组于 2026-12-15 11:38:29 启动，每组答题及反思并发 `4`，批次 `20261215_113829`，提交 [`7b436d2`](https://github.com/koenshen/SkillOpt/tree/7b436d2c24d954473f2a1a3eb5832a877edffa4f)。

| 组别 | tmux 会话 / 同名 socket | CPU 结果绝对路径 |
|---|---|---|
| 原版 | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_full` |
| 仅温和 | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_mild` |
| 温和＋OHEM | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_ohem_q025` |
| 温和＋配对随机 | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_random_matched_q025` |
| 温和＋固定 25% 随机 | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-fixed_random_r025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_fixed_random_r025` |
| 温和＋固定 50% 随机 | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-fixed_random_r050` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_fixed_random_r050` |
| 温和＋固定 75% 随机 | `skillopt-searchqa-ds41f1017-w4-seed43-20261215_113829-fixed_random_r075` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed43_20261215_113829_fixed_random_r075` |

#### SearchQA · `seed=44`

- 七组于 2026-12-15 21:02:23 启动，每组答题及反思并发 `4`，批次 `20261215_210223`，提交 [`7b436d2`](https://github.com/koenshen/SkillOpt/tree/7b436d2c24d954473f2a1a3eb5832a877edffa4f)。

| 组别 | tmux 会话 / 同名 socket | CPU 结果绝对路径 |
|---|---|---|
| 原版 | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-full` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_full` |
| 仅温和 | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-mild` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_mild` |
| 温和＋OHEM | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-ohem_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_ohem_q025` |
| 温和＋配对随机 | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-random_matched_q025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_random_matched_q025` |
| 温和＋固定 25% 随机 | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-fixed_random_r025` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_fixed_random_r025` |
| 温和＋固定 50% 随机 | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-fixed_random_r050` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_fixed_random_r050` |
| 温和＋固定 75% 随机 | `skillopt-searchqa-ds41f1017-w4-seed44-20261215_210223-fixed_random_r075` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_deepseek-v4.1-flash-1017_w4_seed44_20261215_210223_fixed_random_r075` |

#### TriviaQA · `seed=42`

- 六组于 2026-12-16 10:52:33 启动，每组答题及反思并发 `4`，批次 `20261216_105233`，提交 [`7b436d2`](https://github.com/koenshen/SkillOpt/tree/7b436d2c24d954473f2a1a3eb5832a877edffa4f)。
- 数据 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/triviaqa_split`（训练 1,600 题、dev 200 题、test 1,000 题），每轮 40 步，4 轮共 160 步。

| 组别 | tmux 会话 / 同名 socket | CPU 结果绝对路径 |
|---|---|---|
| 仅温和 | `skillopt-triviaqa-ds41f1017-w4-seed42-20261216_105233-mild` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillopt_triviaqa_deepseek-v4.1-flash-1017_w4_seed42_20261216_105233_mild` |
| 温和＋OHEM | `skillopt-triviaqa-ds41f1017-w4-seed42-20261216_105233-ohem_q025` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillopt_triviaqa_deepseek-v4.1-flash-1017_w4_seed42_20261216_105233_ohem_q025` |
| 温和＋配对随机 | `skillopt-triviaqa-ds41f1017-w4-seed42-20261216_105233-random_matched_q025` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillopt_triviaqa_deepseek-v4.1-flash-1017_w4_seed42_20261216_105233_random_matched_q025` |
| 温和＋固定 25% 随机 | `skillopt-triviaqa-ds41f1017-w4-seed42-20261216_105233-fixed_random_r025` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillopt_triviaqa_deepseek-v4.1-flash-1017_w4_seed42_20261216_105233_fixed_random_r025` |
| 温和＋固定 50% 随机 | `skillopt-triviaqa-ds41f1017-w4-seed42-20261216_105233-fixed_random_r050` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillopt_triviaqa_deepseek-v4.1-flash-1017_w4_seed42_20261216_105233_fixed_random_r050` |
| 温和＋固定 75% 随机 | `skillopt-triviaqa-ds41f1017-w4-seed42-20261216_105233-fixed_random_r075` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillopt_triviaqa_deepseek-v4.1-flash-1017_w4_seed42_20261216_105233_fixed_random_r075` |

#### BIRD · `seed=42`

- 两组于 2026-12-19 09:33:09 启动，每组答题及反思并发 `24`，批次 `20261219_093309`，提交 [`65cb57d`](https://github.com/koenshen/SkillOpt/tree/65cb57dff19e4270adfc8244a07632b2a2f8ed7e)。
- 两组均使用新渠道 `https://apicz.boyuerichdata.com/v1`，答题端和优化器均开启完整 Trace（`LLM_TRACE_DIR="$RESULT_DIR/traces"`）。
- SQL 执行超时为 `300s`（`env.sql_timeout=300`），预测 SQL 和标准答案 SQL 共用该时限。
- 数据 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/bird_split`（训练 834 题、dev 200 题、test 500 题），每轮 21 步，4 轮共 84 步。

| 组别 | tmux 会话 / 同名 socket | CPU 结果绝对路径 |
|---|---|---|
| 温和＋固定 25% 随机 | `skillopt-bird-ds1017-apicz-w24-seed42-sql300-20261219_093309-r025` | `/mnt/sdd3/xuancheng/bird-original-runs/skillopt_bird_deepseek-v4.1-flash-1017_apicz_w24_seed42_sql300_20261219_093309_fixed_random_r025` |
| 温和＋固定 50% 随机 | `skillopt-bird-ds1017-apicz-w24-seed42-sql300-20261219_093309-r050` | `/mnt/sdd3/xuancheng/bird-original-runs/skillopt_bird_deepseek-v4.1-flash-1017_apicz_w24_seed42_sql300_20261219_093309_fixed_random_r050` |
