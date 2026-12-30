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

#### SkillOpt 只扩大编辑选择预算（可选）

此设置用于检验每步允许保留更多编辑建议是否能改善 Skill。反思阶段每个小批次仍最多生成 4 条建议，选择阶段再从合并后的候选池中选取编辑。

SearchQA 默认每步可保留的编辑条数上限按余弦曲线从 4 降至 2。在单组命令的 `--cfg-options` 后追加 `optimizer.selection_budget_multiplier=2`，该上限将从 8 降至 4。原版对照不传此参数。

- 两组均保持 `optimizer.learning_rate=4`、`optimizer.min_learning_rate=2` 和 `optimizer.lr_scheduler=cosine`。直接调高 `optimizer.learning_rate` 会同时提高反思阶段的生成上限。
- 倍率须为正整数，适用于 `optimizer.lr_control_mode=fixed` 的非自主调度。倍率作用于调度器的上下限，在每步取整前生效。设为 1 时预算与原版一致。
- 候选数未超过当步预算时，直接保留全部候选。每步实际预算见 `history.json` 中的 `edit_budget`。
- 不同预算请用独立结果目录从头运行。断点恢复时沿用原命令的参数，原来未设置的继续不设置。

#### SkillOpt 从指定训练步恢复（可选）

仅在原实验已停止、初始 Dev 完整且已确认首次受影响的训练步时使用。先检查日志，再指定**需要重做的第一步**，从 1 开始编号。例如第 148 步首次受影响，即使旧目录已经写到了第 150 步，也只保留第 1–147 步。

```bash
export SKILLOPT_RESUME_FROM="/absolute/path/to/old_run"
export SKILLOPT_RESUME_STEP=148
export RESULT_DIR="/absolute/path/to/new_run"
export LLM_TRACE_DIR="$RESULT_DIR/traces"  # 若不开 Trace 则 unset LLM_TRACE_DIR
```

沿用原来单组训练的命令，将 `env.out_root` 指向 `"$RESULT_DIR"`。输出目录必须与旧目录分开且为空，允许启动器预先写入 `run.log` 和 `commit.txt`。同渠道且模型 ID 不变时执行 `unset SKILLOPT_RESUME_CHANNEL`，保持模型、数据集、种子、采样、并发、超时及 token 上限等设置一致。请勿把恢复变量用于批量启动。从头运行前执行 `unset SKILLOPT_RESUME_FROM SKILLOPT_RESUME_STEP SKILLOPT_RESUME_CHANNEL`。

- 支持 SearchQA 系列（含 TriviaQA）和 BIRD 的常规 patch 更新、固定学习率控制（含 cosine 调度）、ESV 和训练采样。暂不支持训练级早停、Skill-aware 反思及带验证门控的慢更新。
- 跨服务器恢复标准 TriviaQA 实验时，可将 `env.split_dir` 改为新机器的 `triviaqa_split` 路径，无需额外开关。新旧目录都须名为 `triviaqa_split`，且新目录下 train、val、test 实际加载的 `items.json` 必须全部通过[仓库清单](data/triviaqa_id_split/split_manifest.json)的 SHA-256 校验。程序不读取旧数据目录，请确认原实验使用了该标准划分。
- 恢复时核对配置、Skill 快照和历史记录，遇到缺失或不一致会报错。若上一轮的慢更新或 Meta Skill 未完整写入，请从上一轮最后一个训练步重新计算。程序不会自动判断哪一步受到了渠道故障影响。
- 旧目录保持只读。新目录仅复制恢复所需的历史文件，不复用重做步骤的答卷。

**注意：同一组实验恢复后可能有多个 Trace 目录。** 每次开启 Trace 时，新请求写入本次结果目录的 `traces/`，旧 Trace 不会自动复制或合并。未开启 Trace 的运行段不会补录。

- **打包交付**时，从最后一次运行的结果目录开始，按 `resume.json` 的 `source` 逐级回溯到最初的实验目录。保留所有来源目录，按运行目录名分开打包各段的 `traces/target.jsonl` 和 `traces/optimizer.jsonl`，避免同名文件互相覆盖。各段的 `first_redone_step` 标明从哪一步开始重做。
- **论文统计**使用最后一次恢复完成后的 `summary.json` 顶层字段 `step_train_dev_tokens`。它已合并保留步骤与重跑步骤的输入、输出 token，包含步内优化和 Dev，不包含初始评估、轮末更新或 Test。有逐请求记录时会计入迟到回执。旧 Trace 可能含有被废弃步骤的请求，直接累加各段 Trace 会把这些请求也算进去。实际费用另计。
- `token_summary` 和 `total_wall_time_s` 只描述本次进程。

#### SkillOpt 跨渠道或切换超算 GLM 模型 ID 续跑（可选）

在上述断点目录和步号之外，用 `SKILLOPT_RESUME_CHANNEL` 选择一个目标渠道。空值、未知渠道或缺少断点参数会报错。答题和优化器都须使用 `openai_compatible`，旧模型 ID 必须一致。按下表同时设置两个角色的新模型、目标地址和密钥。程序会核对实际请求配置，渠道开关不会代填这些参数。

| 目标渠道 | 原模型 ID | 新模型 ID | `OPENAI_COMPATIBLE_BASE_URL` |
|---|---|---|---|
| `scnet` | `deepseek-v4.1-flash-1017` | `DeepSeek-V4.1-Flash-1017` 或 `DeepSeek-V4.1-Flash-1017-Event` | `https://api.scnet.cn/api/llm/v1` |
| `sensetime` | 上述两个超算 DeepSeek ID 之一或 APICZ 的同名 DeepSeek | `deepseek-v4.1-flash-1017` | `https://token.sensetime.com/api/v1` |
| `apicz` | 上述两个超算 DeepSeek ID 之一或商汤的同名 DeepSeek | `deepseek-v4.1-flash-1017` | `https://apicz.boyuerichdata.com/v1` |
| `scnet` | `z-ai/glm-5.3-flash` | `GLM-5.3-Flash` 或 `GLM-5.3-Flash-Event` | `https://api.scnet.cn/api/llm/v1` |
| `scnet` | `GLM-5.3-Flash` | `GLM-5.3-Flash-Event`（也支持反向切换） | `https://api.scnet.cn/api/llm/v1` |
| `apicz` | `GLM-5.3-Flash` 或 `GLM-5.3-Flash-Event` | `z-ai/glm-5.3-flash` | `https://apicz.boyuerichdata.com/v1` |
| `siliconflow` | `z-ai/glm-5.3-flash` | `zai-org/GLM-5.3-Flash` | `https://api.siliconflow.cn/v1` |

切换到超算互联网时，沿用 `SKILLOPT_RESUME_CHANNEL=scnet`，将 `OPENAI_COMPATIBLE_MODEL` 设为量包支持的完整 ID，严格区分大小写。每段内答题与优化器的 ID 必须完全相同。请求和 `resume.json` 保留实际 ID。

在超算互联网内更换 GLM 量包时，`SKILLOPT_RESUME_FROM` 指向最近一段超算结果目录，`SKILLOPT_RESUME_STEP` 填需要重做的第一步。若从 `GLM-5.3-Flash` 切到 Event 版，在原单组命令中设置以下变量，两个角色均使用新 ID 和对应密钥。

```bash
export SKILLOPT_RESUME_CHANNEL=scnet
export OPENAI_COMPATIBLE_BASE_URL="https://api.scnet.cn/api/llm/v1"
export OPENAI_COMPATIBLE_MODEL="GLM-5.3-Flash-Event"
```

反向切换时把模型名改为 `GLM-5.3-Flash`。同渠道切换仅限上述两个 GLM ID 互换。只换密钥、模型 ID 不变时，仍须取消渠道开关。

仅 GLM 切到硅基流动时允许将答题和反思并发调整为正整数。其余路径保持原并发。种子、采样、Dev 检查批量、编辑倍率、超时和 token 上限等仍须沿用原配置。

下面以 BIRD RTS 25%、2× 编辑预算、seed 42 从商汤切到超算为例。假设原进程已停止且前 70 步有效，从第 71 步重做。请在 SkillOpt 仓库根目录执行，按实际断点替换目录、步号及原实验参数。括号将变量限制在本次启动。

```bash
(
  export SKILLOPT_RESUME_FROM="/absolute/path/to/old_run"
  export SKILLOPT_RESUME_STEP=71
  export SKILLOPT_RESUME_CHANNEL=scnet
  export OPENAI_COMPATIBLE_BASE_URL="https://api.scnet.cn/api/llm/v1"
  export OPENAI_COMPATIBLE_MODEL="DeepSeek-V4.1-Flash-1017"
  unset OPTIMIZER_OPENAI_COMPATIBLE_{BASE_URL,MODEL,API_KEY} TARGET_OPENAI_COMPATIBLE_{BASE_URL,MODEL,API_KEY}
  read -rsp 'SCNet API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072 TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  RESULT_DIR="/absolute/path/to/new_run"
  export LLM_TRACE_DIR="$RESULT_DIR/traces"
  .venv/bin/python -Bu scripts/train.py --config configs/bird/default.yaml --cfg-options \
    model.backend=openai_compatible model.optimizer_backend=openai_compatible model.target_backend=openai_compatible \
    "model.optimizer=$OPENAI_COMPATIBLE_MODEL" "model.target=$OPENAI_COMPATIBLE_MODEL" \
    "env.out_root=$RESULT_DIR" env.split_dir=/data/xuancheng/datasets/bird_split \
    env.db_root=/data/xuancheng/datasets/bird/dev_databases env.sql_timeout=300 \
    env.workers=24 gradient.analyst_workers=24 env.max_completion_tokens=131072 \
    train.seed=42 train.num_epochs=4 train.sampling_mode=fixed_random train.fixed_keep_ratio=0.25 \
    optimizer.selection_budget_multiplier=2 evaluation.selection_early_stop=true \
    evaluation.selection_early_stop_batch=24 evaluation.train_early_stop=false evaluation.eval_test=true
)
```

核对新目录的 `resume.json`。例如 `scnet_migration` 记录新旧模型、并发和目标端点，不保存密钥。商汤与 APICZ 共用 DeepSeek 模型 ID，单凭旧配置无法确定原渠道，请在实验记录中保留来源。后续同渠道且模型 ID 不变时取消渠道开关。

#### SkillOpt 超算互联网请求速率限制

从头运行和续跑都自动生效，无需新开关。仅当 `openai_compatible` 请求发往 `api.scnet.cn`、HTTP 状态码为 429 且消息包含 `Request Rate Reaches Maximum Limit` 时，答题和优化器才使用以下等待策略。

- 每个请求从首次命中限流起最多等待 6 小时。前 3 次等待分别在 15–30、30–60、60–120 秒内随机取值，此后为 90–180 秒。若 `Retry-After` 指定更久的等待时间（秒数或 HTTP 日期），则遵守该时间，仍受 6 小时上限约束。
- 等待不消耗普通重试次数，只暂停受影响题目的整题计时。SQL 执行超时保持原值。恢复后重发原请求，成功响应只计一次用量和 Trace。到期仍未恢复时，当前实验以退出码 1 结束，受阻题目不计为答错。日志标记分别为 `SCNET RATE LIMIT`、`SCNET RATE RECOVERED` 和 `SCNET RATE EXHAUSTED`。
- 其他 429（包括 `Token Plan quota has been exceeded`）仍走通用限流逻辑，等待预算由 `OPENAI_COMPATIBLE_RATE_LIMIT_MAX_WAIT_SECONDS` 控制，默认 1800 秒。商汤 400001 额度等待仍为每 180 秒一次，最多 120 轮。

#### SkillCome 只扩大编辑选择预算（可选）

按 [SkillCome README](https://github.com/koenshen/SkillCome/blob/main/README.md) 第 3 节定义 `run_skillcome` 后，用第四个参数指定倍率。例如，`run_skillcome searchqa rts025 42 2` 将每步编辑选择上限从 4→2 调为 8→4，普通反思和对比反思的生成上限保持不变。原版预算对照省略第四个参数。

#### SkillCome 从指定训练步恢复（可选）

默认不设置恢复变量。确认原进程已停止后，先按 [SkillCome README](https://github.com/koenshen/SkillCome/blob/main/README.md) 第 2、3 节配置模型、密钥和并发，并在同一 Bash 终端定义 `run_skillcome`。下面以 BIRD 原版、seed 42 为例，保留第 1–33 步，从第 34 步重新采样。函数会创建独立的 tmux 和新结果目录，括号内的设置只对本次启动生效。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=34
  TRACE=1
  run_skillcome bird full 42
)
```

- 指定**需要重做的第一步**，从 1 开始。普通恢复时，模型标识、数据、种子、策略、并发、超时和 token 上限沿用原实验。若轮末慢更新或 Meta Skill 未写完，从该轮最后一步重做。仅重测 Test 时填总步数加一。
- 恢复会重建采样器、双重记忆、编辑预算和验证历史。新旧 Trace 分段保存，按 `resume.json` 的 `source` 和 `first_redone_step` 追溯。旧实验没有累计快照时，须保留原始 Trace 和文件时间戳，迟到回执可能造成边界误差。续跑后保留 `resume_usage/`，供再次恢复。
- **论文统计**读取新目录 `phase_token_usage.json` 的 `train_dev`，已包含保留步骤的消耗，请勿再加旧目录。`summary.json` 的 `token_summary` 包含有效历史和本次调用，`segment_token_summary` 与耗时只覆盖本次进程。

#### SkillCome 跨渠道或切换超算 GLM 模型 ID 续跑（可选）

先确认原进程已停止，再按 [SkillCome README](https://github.com/koenshen/SkillCome/blob/main/README.md) 第 3 节在当前 Bash 终端重新定义 `run_skillcome`。SkillCome 支持上表的渠道路径，使用自己的 `SKILLCOME_RESUME_CHANNEL`。DeepSeek 的商汤、超算互联网与 APICZ 切换示例见该 README 第 5.1 节。下面两个 GLM 示例要求答题端和优化器原先都使用 `z-ai/glm-5.3-flash`。将 `SKILLCOME_RESUME_FROM` 替换为该组旧结果目录，`SKILLCOME_RESUME_STEP` 填首次受影响、需要重新采样的步号。

用 `SKILLCOME_RESUME_CHANNEL` 选择一个目标渠道。若当前终端设置过旧开关，先执行 `unset SKILLCOME_RESUME_SILICONFLOW`。同渠道且模型 ID 不变时执行 `unset SKILLCOME_RESUME_CHANNEL`，不要赋空值。

| 目标渠道 | `SKILLCOME_RESUME_CHANNEL` | 答题和优化器的新模型 ID | 答题和反思并发 |
|---|---|---|---|
| 硅基流动 | `siliconflow` | `zai-org/GLM-5.3-Flash` | 可调整为正整数 |
| 超算互联网 | `scnet` | `GLM-5.3-Flash` 或 `GLM-5.3-Flash-Event` | 两项均须与原配置一致 |

两个角色必须同时切换到对应模型和端点。数据路径、种子、采样策略、Dev 早停检查批量、编辑预算、超时和 token 上限等沿用原配置。下列示例均启用并行采样和完整 Trace，括号内的设置仅对本次启动生效。

##### 硅基流动（SiliconFlow）

以 TriviaQA Original、seed 44 为例，保留前 128 步，从第 129 步重新采样，答题和反思并发从 2 调至 24。完成第 160 步后自动评测 Test。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=129
  export SKILLCOME_RESUME_CHANNEL=siliconflow
  export SKILLCOME_RESUME_SOURCE_CHANNEL=apicz
  export OPENAI_COMPATIBLE_BASE_URL="https://api.siliconflow.cn/v1"
  export OPENAI_COMPATIBLE_MODEL="zai-org/GLM-5.3-Flash"
  read -rsp 'SiliconFlow API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export SKILLOPT_WORKERS=24
  export SKILLCOME_PARALLEL_ROLLOUT=1
  TRACE=1
  run_skillcome triviaqa full 44
)
```

##### 超算互联网（SCNet）

按量包支持的 ID 设置 `OPENAI_COMPATIBLE_MODEL`，旧版量包可继续使用 `GLM-5.3-Flash-Event`。以下示例对应 BIRD Original、seed 44，保留前 3 步，从第 4 步重新采样。示例采用 `/data` 目录布局，答题和反思并发均为 24，BIRD 的 SQL 超时由启动函数设为 300 秒。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=4
  export SKILLCOME_RESUME_CHANNEL=scnet
  export SKILLCOME_RESUME_SOURCE_CHANNEL=apicz
  export OPENAI_COMPATIBLE_BASE_URL="https://api.scnet.cn/api/llm/v1"
  export OPENAI_COMPATIBLE_MODEL="GLM-5.3-Flash"
  read -rsp 'SCNet API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export SKILLCOME_CODE_ROOT=/data/github
  export SKILLCOME_SPLIT_DIR=/data/datasets/bird_split
  export SKILLCOME_BIRD_DB_ROOT=/data/datasets/bird/dev_databases
  export SKILLCOME_RUNS_ROOT=/data/experiments/bird
  export SKILLCOME_DEV_BATCH=4
  export SKILLOPT_WORKERS=24
  export SKILLCOME_PARALLEL_ROLLOUT=1
  TRACE=1
  run_skillcome bird full 44
)
```

对照 [experiments.csv 的历史记录](https://github.com/koenshen/SkillOpt/blob/5ddb5f2c8a714a24b91768ff656e3ff0b27b5139/experiments.csv#L156-L158) 中 2026-12-27 停止的三组 SkillCome GLM BIRD 实验，每次选一行，将该组的 `result_dir` 填入 `SKILLCOME_RESUME_FROM`，并同步替换下列三项。`SKILLCOME_DEV_BATCH` 对应旧 `config.json` 的 `selection_early_stop_batch`，与训练批量和推理并发分别设置。

| seed 44 实验 | `SKILLCOME_RESUME_STEP` | `SKILLCOME_DEV_BATCH` | 启动命令 |
|---|---:|---:|---|
| Original | 4 | 4（关闭 Dev 早停） | `run_skillcome bird full 44` |
| RTS 25% | 4 | 24 | `run_skillcome bird rts025 44` |
| RTS 50% | 2 | 24 | `run_skillcome bird rts050 44` |

若源目录已经在超算互联网，且要在 `GLM-5.3-Flash` 和 `GLM-5.3-Flash-Event` 之间切换，沿用上面的超算示例，将恢复目录和步号改为该段实际值，设置 `SKILLCOME_RESUME_CHANNEL=scnet` 和目标模型 ID。将可选来源声明改为 `SKILLCOME_RESUME_SOURCE_CHANNEL=scnet` 或执行 `unset SKILLCOME_RESUME_SOURCE_CHANNEL`，不能沿用 `apicz`。

##### 核对迁移记录

- 在新目录的 `resume.json` 中核对 `source`、`first_redone_step` 和 `retained_steps`。对应的 `siliconflow_migration` 或 `scnet_migration` 会记录迁移前后的模型、并发和目标端点，不记录密钥。`SKILLCOME_RESUME_SOURCE_CHANNEL` 可选，用于声明原渠道。
- 保留旧目录、Trace 和原始时间戳。新 Trace 分段保存，历史用量按上节口径累计。渠道和并发变化可能影响输出、延迟及超时率。

#### SkillCome 首轮完成后并行采样（可选）

默认逐轮串行采样。要在 SearchQA、TriviaQA 或 BIRD 上启用并行采样，在调用 `run_skillcome` 前设置以下变量。括号将开关限制在本次启动。

```bash
(
  export SKILLCOME_PARALLEL_ROLLOUT=1
  run_skillcome bird full 42
)
```

- 每个训练步先完成第 1 轮采样，再并行执行后 7 轮。各轮共用 `SKILLOPT_WORKERS` 指定的答题并发上限，设为 24 时合计最多同时执行 24 个答题任务。
- 结果按轮次编号汇总，补采规则不变。同轮内仍按返回顺序记录，实际延迟和超时可能影响失败摘要、后续反思输入和 token 消耗。
- 并行采样可与普通恢复和跨渠道恢复组合。普通恢复及 SCNet 迁移须保持原并发，SiliconFlow 迁移可调整并发。未设置 `SKILLCOME_PARALLEL_ROLLOUT` 或设为 `0` 时沿用串行流程。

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

## 第三部分　服务器迁移与实验数据备份

### 1. 备份位置与范围

原 CPU 服务器（`ssh cpu`）上的实验产物已分两轮进行无损压缩备份，保存在本地 Mac 的下载目录：

```text
/Users/xuancheng/Downloads/
├── skillopt-csv-first-20261223-6c9e227.tar.zst
├── skillopt-csv-first-20261223-6c9e227.tar.zst.sha256
├── skillopt-csv-second-20261227-79bf5c3.tar.zst
└── skillopt-csv-second-20261227-79bf5c3.tar.zst.sha256
```

| 备份 | CSV 对应版本 | 实验目录 | 实验文件 | 原始大小 | 压缩大小 |
|---|---|---:|---:|---:|---:|
| 第一轮 | `6c9e227` | 211 | 5,817,158 | 71.23 GiB | 6.71 GiB |
| 第二轮（增量） | `79bf5c3` | 49 | 1,189,512 | 23.38 GiB | 1.56 GiB |
| 合计 | | 260 | 7,006,670 | 94.60 GiB | 8.28 GiB |

两轮备份的实验目录互不重叠，覆盖上述 CSV 版本中原 CPU 服务器上全部现存的相关实验目录，包括历史失败实验、中断实验及断点恢复来源目录。

备份保留 SearchQA、TriviaQA 和 BIRD 的实验产物。Git 已追踪的源码、原始数据集、数据库、虚拟环境及其他服务器上的实验不在备份范围内。

### 2. 备份内容与目录结构

压缩包保留相对于原服务器 `/mnt/sdd3/xuancheng/` 的目录结构。

```text
├── searchqa-original-runs/
├── triviaqa-original-runs/
├── bird-original-runs/
├── code/github/SkillOpt/outputs/
└── manifest/
    ├── directories.csv
    ├── files.sha256
    ├── git_commits.csv
    ├── counts.json
    ├── deferred.csv
    ├── unavailable_historical.csv
    └── RESTORE.txt
```

不同算法的输出结构有所差异。以下为 SkillOpt 和 SkillCome 的主要分析文件。

| 相对实验目录的路径 | 用途 |
|---|---|
| `config.json` | 实验参数及模型配置 |
| `history.json` | 训练历史、采样记录、编辑预算及候选接受情况 |
| `summary.json` | 最终实验结果及 Token 统计 |
| `phase_token_usage.json` | 分阶段 Token 消耗（适用时） |
| `selection_eval_baseline/results.jsonl` | 初始 Skill 的验证结果 |
| `steps/step_*/rollout/` | 训练执行轨迹 |
| `steps/step_*/selection_eval/` | 候选 Skill 的逐题验证结果 |
| `steps/step_*/merged_patch.json` | 合并后的编辑建议 |
| `steps/step_*/ranked_edits.json` | 排序及筛选后的编辑建议 |
| `steps/step_*/edit_apply_report.json` | 编辑实际执行情况 |
| `skills/`、`best_skill.md` | 历史 Skill 快照及最佳 Skill |
| `test_eval/results.jsonl` | 最佳 Skill 的逐题测试结果 |
| `traces/target.jsonl` | 答题模型完整调用记录 |
| `traces/optimizer.jsonl` | 优化器完整调用记录 |
| `resume.json` | 断点恢复来源及历史用量 |
| `run.log` | 运行日志、异常及重试记录 |

两轮备份共保存 194 个开启双端 Trace 的实验目录，包含 1,854,309 条 Target 调用和 95,532 条 Optimizer 调用，共约 49.22 GiB。早期未开启 Trace 的实验仍保留其原有实验产物。

### 3. 完整性校验

在 Mac 上执行：

```bash
cd ~/Downloads

shasum -a 256 -c skillopt-csv-first-20261223-6c9e227.tar.zst.sha256
shasum -a 256 -c skillopt-csv-second-20261227-79bf5c3.tar.zst.sha256
```

两个文件均返回 `OK` 表示整包校验通过。

两轮备份均已完成整包 SHA-256 校验及包内全部实验文件的逐文件 SHA-256 校验。

### 4. 无需完整解压即可进行数据分析

**优先采用流式读取。** 两个压缩包完整解压预计需要超过 113 GiB 磁盘空间。仅进行数据统计、验证回放或 Trace 提取时，可以在内存中实时解压并读取指定文件，无需将整个压缩包展开到磁盘。

Mac 需要安装 `zstd`，并使用系统自带的 `tar` 和 Python 3。

```bash
brew install zstd
```

设置两个压缩包的路径：

```bash
BACKUP1="$HOME/Downloads/skillopt-csv-first-20261223-6c9e227.tar.zst"
BACKUP2="$HOME/Downloads/skillopt-csv-second-20261227-79bf5c3.tar.zst"

set -o pipefail
```

**查询实验所在的压缩包。**

```bash
zstd -dc "$BACKUP1" | tar -xOf - manifest/directories.csv
zstd -dc "$BACKUP2" | tar -xOf - manifest/directories.csv
```

也可以根据实验名称筛选：

```bash
zstd -dc "$BACKUP2" | tar -xOf - manifest/directories.csv \
    | grep 'skillcome_bird'
```

`experiments.csv` 中的 `result_dir` 去掉 `/mnt/sdd3/xuancheng/` 前缀，即为压缩包中的实验相对路径。优先使用完整路径匹配，避免混淆不同种子、策略和重跑版本。

**示例：重新计算 SkillCome + GLM + BIRD Original 的 Test EA。**

```bash
RUN="bird-original-runs/skillcome_bird_z-ai-glm-5.3-flash_apicz_w24_seed42_sql300_trace_20261224_111514_full_resume38_parallel"

zstd -dc "$BACKUP2" \
    | tar -xOf - "$RUN/test_eval/results.jsonl" \
    | python3 -c '
import json, sys

n = correct = 0
for line in sys.stdin:
    row = json.loads(line)
    n += 1
    correct += row["hard"]

assert n == 500, f"Expected 500 rows, got {n}"
print(f"Test EA = {correct / n:.2%} ({correct:g}/{n})")
'
```

预期输出：

```text
Test EA = 66.60% (333/500)
```

**示例：读取训练历史，统计编辑预算触发率。**

```bash
zstd -dc "$BACKUP2" \
    | tar -xOf - "$RUN/history.json" \
    | python3 -c '
import json, sys

history = json.load(sys.stdin)
triggered = sum(
    (step.get("n_edits_merged") or 0)
    > (step.get("edit_budget") or 0)
    for step in history
)

print("Steps:", len(history))
print("Triggered:", triggered)
print(f"Trigger rate: {triggered / len(history):.2%}")
'
```

**示例：仅提取指定实验的完整 Trace。**

```bash
mkdir -p "$HOME/Downloads/trace-export"

zstd -dc "$BACKUP2" | tar -xf - \
    -C "$HOME/Downloads/trace-export" \
    "$RUN/traces/target.jsonl" \
    "$RUN/traces/optimizer.jsonl"
```

对于需要批量分析多个实验的情况，建议使用 Python 的 `tarfile` 流式模式，每个压缩包只扫描一次，避免反复从头解压。

```python
import json
import subprocess
import tarfile
from pathlib import Path

archives = sorted(
    (Path.home() / "Downloads").glob("skillopt-csv-*.tar.zst")
)

for archive in archives:
    with subprocess.Popen(
        ["zstd", "-dc", str(archive)],
        stdout=subprocess.PIPE,
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                tar.members.clear()

                if not member.isfile():
                    continue

                if not member.name.endswith("/history.json"):
                    continue

                with tar.extractfile(member) as f:
                    history = json.load(f)

                if isinstance(history, list):
                    print(member.name, len(history))

        proc.stdout.read()

        if proc.wait() != 0:
            raise RuntimeError(f"Failed to read {archive}")
```

根据分析需求，将 `history.json` 替换为 `summary.json`、逐题验证结果或其他目标文件。对于大型 Trace JSONL 文件，应逐行读取，避免一次性载入内存。

### 5. 论文数据分析注意事项

- 以 `experiments.csv` 中的 `baseline`、`model`、`benchmark`、`seed`、`repeat`、`strategy` 和 `result_dir` 定位实验，论文统计仅纳入符合对应实验条件的已完成结果。
- ESV 离线回放使用原版实验的完整逐题验证结果，并结合固定验证集顺序和初始验证历史。已提前终止的部分验证记录无法用于恢复未执行题目的真实回答。
- Table 1 中，Random 和 Ever-Wrong First 对每次训练实验各进行 20 次随机排序。第 `r` 次排序使用随机种子 `20261224 + 10000 * s + r`，其中 `s` 为训练种子，`r` 从 0 到 19。
- OHEM 与配对随机采样分析使用 `history.json` 中的 `training_sampling` 记录，反馈统计采用第 2–4 轮。
- 编辑预算分析使用 `n_edits_merged`、`n_edits_ranked`、`edit_apply_summary` 和 `edit_budget`。
- 标准差沿用论文的总体标准差口径（`ddof=0`）。
- Token 统计遵循各方法的 `token_scope` 和 `notes`，避免重复计入 Test、废弃训练步及断点恢复前已经累计的用量。
- **断点恢复实验的完整 Trace 可能分布在两个压缩包中。** 必须沿 `resume.json` 中的 `source` 递归追溯历史实验目录，不能仅提取最后一次运行的 Trace。
- 向外部提供 Trace 前，应核实数据授权范围并检查敏感信息。

#### 5.1 从两轮备份复现 Table 1

在 SkillOpt 仓库根目录执行以下命令。需要 Python 3 和 `zstd`。脚本默认在 `~/Downloads` 查找第 1 节列出的两个压缩包，各顺序读取一次，不解压到磁盘，也不调用模型。

```bash
python3 scripts/reproduce_table1.py
```

迁移后可指定备份目录，并将输出保存为 CSV。若后续台账替换了原实验路径，可用 `--experiments` 指定 `79bf5c3` 版本的 `experiments.csv`。

```bash
python3 scripts/reproduce_table1.py --backup-dir /path/to/backups > table1.csv
```

- 脚本按 `experiments.csv` 定位 SkillOpt Original 的 11 次训练。SearchQA 和 TriviaQA 各用 DeepSeek 和 GLM，训练种子为 42、43、44，其中 GLM + TriviaQA 仅用 42、44。
- 按 `data/{searchqa,triviaqa}_id_split/val/items.json` 的题目顺序还原每份 200 题的答卷。跳过未生成编辑建议和复用验证缓存的步骤，共回放 1,014 个候选，每 4 题检查一次提前停止条件，并与完整验证决策核对。
- Random 与 Ever-Wrong First 使用上文的种子公式，每轮随机化在同一次训练的候选间连续使用同一随机数生成器。Ever-Wrong First 先打乱，再优先排列曾答错或尚无有效记录的题目。仅已评估且有效的回答更新其历史，超时、调用失败及空回答不计为历史错误。Hard First 按已评估题目的历史平均得分升序排列，同分保留原顺序。
- 先计算每次训练中每个候选平均需要验证的题数，再对同一配置的训练种子等权平均，最后对四个配置等权平均。仅在输出时保留一位小数。

### 6. 新服务器完整恢复

建议预留至少 150 GiB 可用空间，使用独立空目录进行恢复。以下命令适用于安装了 GNU tar 和 zstd 的 Linux 服务器。

```bash
BACKUP_DIR="/path/to/backups"
RESTORE_DIR="/path/to/empty/restore"

BACKUP1="$BACKUP_DIR/skillopt-csv-first-20261223-6c9e227.tar.zst"
BACKUP2="$BACKUP_DIR/skillopt-csv-second-20261227-79bf5c3.tar.zst"

mkdir -p "$RESTORE_DIR"
cd "$RESTORE_DIR" || exit 1

# 第一轮
tar --zstd -xf "$BACKUP1"
sha256sum -c --quiet manifest/files.sha256 || exit 1

# 保留第一轮校验清单
mv manifest manifest-first

# 第二轮增量
tar --zstd -xf "$BACKUP2"
sha256sum -c --quiet manifest/files.sha256 || exit 1
```

两轮备份均包含 `manifest/`，因此必须先保留第一轮清单，再解压第二轮。

若新服务器的挂载路径发生变化，读取 `experiments.csv` 和 `resume.json` 中的绝对路径时，应将原 `/mnt/sdd3/xuancheng/` 前缀映射到新的恢复根目录。
