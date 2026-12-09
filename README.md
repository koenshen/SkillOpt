# SkillOpt: Executive Strategy for Self-Evolving Agent Skills

## 261003 self command - install venv
```bash
uv venv --python 3.11.15
source .venv/bin/activate
uv pip install -r requirements.txt

export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24

# default workers: searchqa=24,officeqa=4,livemath=64

export EMBEDDING_BASE_URL="https://api.siliconflow.cn/v1/embeddings"
export EMBEDDING_API_KEY="sk-xxx"
export EMBEDDING_MODEL="BAAI/bge-m3"

export OPENAI_COMPATIBLE_BASE_URL="https://tokenhub.sensetime.com/v1"
export OPENAI_COMPATIBLE_API_KEY="sk-xxx"
export OPENAI_COMPATIBLE_MODEL="deepseek-v4-1-flash/huoshan/huoshan"

export OPENAI_COMPATIBLE_BASE_URL="https://tokenhub.sensetime.com/v1"
export OPENAI_COMPATIBLE_API_KEY="sk-xxx"
export OPENAI_COMPATIBLE_MODEL="glm-5.3-flash/tencent/sfb"

export OPENAI_COMPATIBLE_BASE_URL="https://tokenhub.sensetime.com/v1"
export OPENAI_COMPATIBLE_API_KEY="sk-xxx"
export OPENAI_COMPATIBLE_MODEL="gemini-3.8-flash/vertex_L/qwa"

export OPENAI_COMPATIBLE_BASE_URL="http://106.75.235.194:6077/v1"
export OPENAI_COMPATIBLE_API_KEY="empty"
export OPENAI_COMPATIBLE_MODEL="Qwen3.8-27B"

export OPENAI_COMPATIBLE_BASE_URL="https://tokenhub.sensetime.com/v1"
export OPENAI_COMPATIBLE_API_KEY="sk-xxx"
export OPENAI_COMPATIBLE_MODEL="gpt-5.4-nano"
```

## 261003 self command - data download
```bash
uv pip install -e ".[searchqa]"
python scripts/materialize_searchqa.py

uv pip install -e ".[alfworld]"
uv pip install "alfworld[full]"
alfworld-download

mkdir -p data/raw/livemathematicianbench
hf download LiveMathematicianBench/LiveMathematicianBench \
  --repo-type dataset \
  --local-dir data/raw/livemathematicianbench
python scripts/materialize_livemathematicianbench.py

mkdir -p data/raw/spreadsheetbench
hf download KAKA22/SpreadsheetBench \
  --repo-type dataset \
  --local-dir data/raw/spreadsheetbench
tar -xzf \
  data/raw/spreadsheetbench/spreadsheetbench_verified_400.tar.gz \
  -C data
python scripts/materialize_spreadsheetbench.py

hf auth login
mkdir -p data/raw/officeqa
hf download databricks/officeqa \
  --repo-type dataset \
  --local-dir data/raw/officeqa

# BIRD (text-to-SQL): ID split is in data/bird_id_split; prompts/DBs live in bird-text-to-sql-260820 (read-only)
BIRD_ROOT=/mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820
python scripts/materialize_bird.py \
  --dev-jsonl $BIRD_ROOT/datas/dev_prompt.generated.jsonl \
  --mini-dev-jsonl $BIRD_ROOT/datas/mini_dev_prompt.generated.jsonl
```

## 261003 self command - train and test
```bash
python scripts/train.py \
  --config configs/searchqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=deepseek-v4-1-flash/huoshan/huoshan \
    model.target=deepseek-v4-1-flash/huoshan/huoshan
python scripts/train.py \
  --config configs/searchqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=glm-5.3-flash/tencent/sfb \
    model.target=glm-5.3-flash/tencent/sfb
python scripts/train.py \
  --config configs/searchqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=Qwen3.8-27B \
    model.target=Qwen3.8-27B
python scripts/train.py \
  --config configs/searchqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=gpt-5.4-nano \
    model.target=gpt-5.4-nano


python scripts/train.py \
  --config configs/livemathematicianbench/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=deepseek-v4-1-flash/huoshan/huoshan \
    model.target=deepseek-v4-1-flash/huoshan/huoshan
python scripts/train.py \
  --config configs/livemathematicianbench/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=glm-5.3-flash/tencent/sfb \
    model.target=glm-5.3-flash/tencent/sfb
python scripts/train.py \
  --config configs/livemathematicianbench/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=Qwen3.8-27B \
    model.target=Qwen3.8-27B
python scripts/train.py \
  --config configs/livemathematicianbench/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=gpt-5.4-nano \
    model.target=gpt-5.4-nano


python scripts/train.py \
  --config configs/officeqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    env.data_dirs=data/raw/officeqa/treasury_bulletins_parsed/transformed \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=deepseek-v4-1-flash/huoshan/huoshan \
    model.target=deepseek-v4-1-flash/huoshan/huoshan
python scripts/train.py \
  --config configs/officeqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    env.data_dirs=data/raw/officeqa/treasury_bulletins_parsed/transformed \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=glm-5.3-flash/tencent/sfb \
    model.target=glm-5.3-flash/tencent/sfb
python scripts/train.py \
  --config configs/officeqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    env.data_dirs=data/raw/officeqa/treasury_bulletins_parsed/transformed \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=Qwen3.8-27B \
    model.target=Qwen3.8-27B
python scripts/train.py \
  --config configs/officeqa/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    env.data_dirs=data/raw/officeqa/treasury_bulletins_parsed/transformed \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=gpt-5.4-nano \
    model.target=gpt-5.4-nano


export ALFWORLD_DATA="$HOME/.cache/alfworld"
python scripts/train.py \
  --config configs/alfworld/default.yaml \
  --cfg-options \
    env.max_completion_tokens=20480
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=deepseek-v4-1-flash/huoshan/huoshan \
    model.target=deepseek-v4-1-flash/huoshan/huoshan

python scripts/train.py \
  --config configs/spreadsheetbench/default.yaml \
  --cfg-options \
    env.max_completion_tokens=20480
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=deepseek-v4-1-flash/huoshan/huoshan \
    model.target=deepseek-v4-1-flash/huoshan/huoshan

python scripts/train.py \
  --config configs/bird/default.yaml \
  --cfg-options \
    env.workers="${SKILLOPT_WORKERS}" \
    env.max_completion_tokens="${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}" \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer=deepseek-v4.1-flash-0910/huoshan/huoshan \
    model.target=deepseek-v4.1-flash-0910/huoshan/huoshan
```

## 261003 self command - # self test
```bash
python test-phase/searchqa_test.py --mode cover --num-skills 5
python test-phase/searchqa_test.py --mode best_repeat --num-skills 5
python test-phase/searchqa_test.py --mode top_k --num-skills 5
python test-phase/searchqa_test.py --mode cover_vote_last --num-skills 5
python test-phase/searchqa_test.py --mode best_vote_global --num-skills 5
python test-phase/searchqa_test.py --mode vote_global --num-skills 5
python test-phase/searchqa_test.py --mode vote_global_milp --num-skills 5
python test-phase/searchqa_test.py --mode max_cover_milp --num-skills 5
python test-phase/searchqa_test.py --mode best_max_cover_milp --num-skills 5

export ALFWORLD_DATA="$HOME/.cache/alfworld"
python test-phase/alfworld_test.py \
  --input-root outputs/skillopt_alfworld_bailian-deepseek-v4-flash-0731_20261004_030059 \
  --mode best_repeat \
  --num-skills 5
  
python test-phase/spreadsheetbench_test.py \
  --input-root outputs/skillopt_spreadsheetbench_bailian-deepseek-v4-flash-0731_20261004_035613 \
  --mode top_k \
  --num-skills 5
python test-phase/spreadsheetbench_test.py \
  --input-root outputs/skillopt_spreadsheetbench_bailian-deepseek-v4-flash-0731_20261004_035613 \
  --mode top_k \
  --num-skills 5
  
python test-phase/officeqa_test.py \
  --input-root outputs/skillopt_officeqa_bailian-deepseek-v4-flash-0731_20261005_040355 \
  --mode top_k \
  --num-skills 5
  
python test-phase/livemathematicianbench_test.py \
  --input-root outputs/skillopt_livemathematicianbench_bailian-deepseek-v4-flash-0731_20261005_034349 \
  --mode top_k \
  --num-skills 5
python test-phase/livemathematicianbench_test.py \
  --input-root outputs/skillopt_livemathematicianbench_bailian-deepseek-v4-flash-0731_20261005_034349 \
  --mode best_repeat \
  --num-skills 5
```

## 261003 self command - self check
```bash
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_234948_vote_global_numskills5 \
  --dataset searchqa
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261004_015929_top_k_numskills9 \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315 \
  --dataset searchqa \
  --policy coalition \
  --override-margin 0.05
# re-generate questions with divergent answers with few-shot
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261006_021120_top_k_numskills3 \
  --dataset searchqa \
  --policy rag \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315
# ablation with rag: re-generate questions with divergent answers without few-shot
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261006_021120_top_k_numskills3 \
  --dataset searchqa \
  --policy no_rag \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315
# ablation with rag: three stage round by k=k
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261006_021120_top_k_numskills3 \
  --dataset searchqa \
  --policy rag_matrix \
  --matrix-samples 5

# ablation with fine-grain
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261004_015929_top_k_numskills9 \
  --dataset searchqa \
  --policy rag_plus \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261004_015929_top_k_numskills9 \
  --dataset searchqa \
  --policy rag_plus_history \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261004_015929_top_k_numskills9 \
  --dataset searchqa \
  --policy rag_plus_history_candidate \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261004_015929_top_k_numskills9 \
  --dataset searchqa \
  --policy rag_plus_history_show_self \
  --gate-root outputs/skillopt_searchqa_bailian-deepseek-v4-flash-0731_20261003_012315
  
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_officeqa_bailian-deepseek-v4-flash-0731_20261006_045154_top_k_numskills5 \
  --dataset officeqa \
  --policy rag \
  --gate-root outputs/skillopt_officeqa_bailian-deepseek-v4-flash-0731_20261005_040355
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_spreadsheetbench_bailian-deepseek-v4-flash-0731_20261006_045110_top_k_numskills5 \
  --dataset spreadsheetbench \
  --policy rag \
  --gate-root outputs/skillopt_spreadsheetbench_bailian-deepseek-v4-flash-0731_20261004_035613
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_livemathematicianbench_bailian-deepseek-v4-flash-0731_20261006_222705_top_k_numskills5 \
  --dataset livemathematicianbench \
  --policy rag \
  --gate-root outputs/skillopt_livemathematicianbench_bailian-deepseek-v4-flash-0731_20261005_034349

# 261012-1000 gpt-5.4-nano
python test-phase/test_vote_result.py \
  --input-root outputs/skillopt_searchqa_gpt-5.4-nano_20261008_062902_top_k_numskills5 \
  --dataset searchqa \
  --policy rag_plus_history_show_self \
  --gate-root outputs/skillopt_searchqa_gpt-5.4-nano_20261008_040547




# 261010-0752
append to command "--input-root outputs/skillopt_searchqa_gpt-5.4-nano_20261008_040547"
append to command "--input-root outputs/skillopt_searchqa_deepseek-v4-1-flash-huoshan-huoshan_20261008_042358"
append to command "--input-root outputs/skillopt_searchqa_glm-5.3-flash-tencent-sfb_20261008_052127"
append to command "--input-root outputs/skillopt_searchqa_Qwen3.8-27B_20261008_050556"

python test-phase/searchqa_test.py --mode best_repeat --num-skills 5
python test-phase/searchqa_test.py --mode top_k --num-skills 5
python test-phase/searchqa_test.py --mode best_repeat --num-skills 7
python test-phase/searchqa_test.py --mode top_k --num-skills 7

# 261010-0752
append to command "--input-root outputs/skillopt_officeqa_gpt-5.4-nano_20261008_051639"
append to command "--input-root outputs/skillopt_officeqa_deepseek-v4-1-flash-huoshan-huoshan_20261008_153125"

python test-phase/officeqa_test.py --mode best_repeat --num-skills 5
python test-phase/officeqa_test.py --mode top_k --num-skills 5
python test-phase/officeqa_test.py --mode best_repeat --num-skills 7
python test-phase/officeqa_test.py --mode top_k --num-skills 7

# 261010-0752
append to command "--input-root outputs/skillopt_livemathematicianbench_gpt-5.4-nano_20261008_043258"
append to command "--input-root outputs/skillopt_livemathematicianbench_deepseek-v4-1-flash-huoshan-huoshan_20261008_102339"

python test-phase/livemathematicianbench_test.py --mode best_repeat --num-skills 5
python test-phase/livemathematicianbench_test.py --mode top_k --num-skills 5
python test-phase/livemathematicianbench_test.py --mode best_repeat --num-skills 7
python test-phase/livemathematicianbench_test.py --mode top_k --num-skills 7

# 261108 searchqa: deepseek-v4-1-flash + Qwen3.8-27B, top_k/best_repeat k=3,5,7 + rag_plus_history_show_self
# one tmux session per job; logs in logs/<session>.{infer,showself}.log
export OPENAI_COMPATIBLE_API_KEY="sk-xxx"
export EMBEDDING_API_KEY="sk-xxx"
bash test-phase/launch_searchqa_dpskv41_qwen.sh        # all 12 jobs
bash test-phase/launch_searchqa_dpskv41_qwen.sh dpsk   # only deepseek-v4-1-flash (6 jobs)
bash test-phase/launch_searchqa_dpskv41_qwen.sh qwen   # only Qwen3.8-27B (6 jobs)
SKILLOPT_WORKERS=12 bash test-phase/launch_searchqa_dpskv41_qwen.sh qwen   # lower per-job concurrency (default 24)
```
## 261120 early-stop experiments: SearchQA / TriviaQA / HotpotQA / BIRD

Reproduction notes for the validation-early-stop (`selection_early_stop`) and
training-early-stop (`train_early_stop`) experiments. Everything below is
recorded from the runs themselves (`config.json` + `summary.json` in
`outputs/<run>/`), not from memory. Runs live on `ssh cpu` under
`/mnt/sdd3/xuancheng/code/github/SkillOpt`.

### Context: two early stops

| switch | what it does | exact? |
|---|---|---|
| `evaluation.selection_early_stop` + `selection_early_stop_batch` | When validating one candidate, evaluate dev items in batches, ordered hardest-first by historical per-item score, and stop once `(correct_so_far + remaining) / n <= current_score`. The gate decision is identical to a full evaluation. Accepted candidates are always scored on every item. | **yes** — the reject decision is a bound argument |
| `evaluation.train_early_stop` (+ `_rho`, `_k`, `_delta`, `_lambda`, `_min_steps`) | End the whole run once recent candidates show no paired progress over the current skill: per step `z = (gained - lost) / sqrt(discordant)`, `cusum = max(0, cusum + z - delta)`, counter of steps with `cusum == 0`; stop after step `>= max(min_steps, ceil(rho * total_steps))` when the counter `>= k`. May stop mid-epoch, in which case the end-of-epoch slow update / meta skill are skipped. | **no** — a later step might still have improved the skill |

Both switches are off by default; with them off the training loop behaves exactly
as before. Implementation: `skillopt/evaluation/early_stop.py`,
`skillopt/evaluation/train_early_stop.py` (new in 7551cc5). Tests:
`tests/test_selection_early_stop.py`, `tests/test_train_early_stop.py`.

### Shared recipe

All 16 runs below use the same recipe; only the three items marked **[var]** change.
All 16 finished by 2026-11-21 01:49; the table holds the measured values.

```bash
# on ssh cpu, in /mnt/sdd3/xuancheng/code/github/SkillOpt
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24                       # read by test-phase only
export OPENAI_COMPATIBLE_BASE_URL="https://tokenhub.sensetime.com/v1"
export OPENAI_COMPATIBLE_API_KEY="sk-..."        # tokenhub key
export OPENAI_COMPATIBLE_MODEL="deepseek-v4.1-flash-1017/huoshan/sfc"

python scripts/train.py \
  --config configs/<bench>/default.yaml \
  --cfg-options \
    env.workers=24 \
    env.max_completion_tokens=131072 \
    model.backend=openai_compatible \
    model.optimizer_backend=openai_compatible \
    model.target_backend=openai_compatible \
    model.optimizer="$OPENAI_COMPATIBLE_MODEL" \
    model.target="$OPENAI_COMPATIBLE_MODEL" \
    <early-stop flags> \
    env.out_root=outputs/<run name>
```

Effective config common to the runs listed here (values come from `configs/_base_/default.yaml`
unless overridden): `num_epochs=4`, `batch_size=40`, `accumulation=1`,
`seed=42`, `split_seed=42`, `edit_budget=4`, `lr_scheduler=cosine`,
`lr_control_mode=fixed`, `skill_update_mode=patch`, `use_gate=true`,
`gate_metric=hard`, `use_slow_update=true` with
`slow_update_gate_with_selection=false`, `use_meta_skill=true`,
`reasoning_effort=medium`, `max_completion_tokens=131072`.

**[var] model name.** Runs started 2026-11-18 and 2026-11-19 use
`deepseek-v4.1-flash-1017/huoshan/sfc`; runs started 2026-11-20 use
`deepseek-v4.1-flash-1017/huoshan_L/sfc`. The provider renamed the endpoint; the
served model is the same. The out_root names keep these apart:
`deepseek-v4.1-flash-1017` (plain) vs `deepseek-v4.1-flash-1017L` (`_L`).

**[var] early-stop flags.**

| arm | flags |
|---|---|
| FULL (baseline) | *(none)* |
| ES (dev early stop only) | `evaluation.selection_early_stop=true evaluation.selection_early_stop_batch=4` |
| AGG ρ=0.75 | the ES flags + `evaluation.train_early_stop=true evaluation.train_early_stop_rho=0.75` |
| AGG ρ=0.50 | the ES flags + `evaluation.train_early_stop=true evaluation.train_early_stop_rho=0.50` |

The other `train_early_stop_*` values stay at their defaults: `k=3`,
`delta=0.5`, `lambda=0.6`, `min_steps=10`.

**[var] benchmark config, splits, and run name.**

| bench | `--config` | `split_dir` | train / val / test | steps/epoch × 4 | `out_root` suffix |
|---|---|---|---|---|---|
| SearchQA | `configs/searchqa/default.yaml` | `data/searchqa_split` | 400 / 200 / 1,400 | 10 × 4 = 40 | `skillopt_searchqa_deepseek-v4.1-flash-1017[L]_<TS>_<arm>` |
| TriviaQA | `configs/triviaqa/default.yaml` | `data/triviaqa_split` | 1,600 / 200 / 1,000 | 40 × 4 = 160 | `skillopt_triviaqa_deepseek-v4.1-flash-1017[L]_<TS>_<arm>` |
| HotpotQA | `configs/hotpotqa/default.yaml` | `data/hotpotqa_split` | 1,600 / 200 / 1,000 | 40 × 4 = 160 | `skillopt_hotpotqa_deepseek-v4.1-flash-1017[L]_<TS>_<arm>` |
| BIRD | `configs/bird/default.yaml` | `data/bird_split` | 834 / 200 / 500 | 21 × 4 = 84 | `skillopt_bird_deepseek-v4.1-flash-1017[L]_<TS>_<arm>` |

`<arm>` is `earlystop_b4` (ES), `fullval` (FULL), `agg_b4_rho075`, or
`agg_b4_rho050`. `<TS>` is the timestamp in the run directory name.
BIRD additionally reads
`env.db_root=/mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/data_dev/dev_databases`
(read-only) and uses `exec_timeout=300`, `sql_timeout=30`, both from its config.

### Data that must exist before reproducing

```bash
# SearchQA
python scripts/materialize_searchqa.py

# TriviaQA (rc.web) and HotpotQA (distractor), both via the SearchQA adapter
python scripts/materialize_triviaqa.py --output-dir data/triviaqa_split --train 1600 --val 200 --test 1000
python scripts/materialize_hotpotqa.py --output-dir data/hotpotqa_split --train 1600 --val 200 --test 1000

# BIRD (needs the prompt files from the bird-text-to-sql checkout)
python scripts/materialize_bird.py \
  --dev-jsonl /mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/datas/dev_prompt.generated.jsonl \
  --mini-dev-jsonl /mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/datas/mini_dev_prompt.generated.jsonl
```

Initial skills are the per-bench files listed as `env.skill_init` in each config
(`skillopt/envs/<bench>/skills/initial.md`).

### Run inventory and measured results

Everything is read from `outputs/<run>/summary.json`. Percentages are savings
against the matching FULL run of the same benchmark. `test best` is the best-on-dev
skill scored on the held-out test split; `test final` is the last skill.

| benchmark | run | model | steps run | stop step | best step | total tokens | train+dev tokens | test best | test final | wall |
|---|---|---|---|---|---|---|---|---|---|---|
| SearchQA | ES (dev early stop, b=4) | 1017 | 40/40 | - | 4 | 32.45M (53.6%) | 20.11M (61.2%) | 0.8307 | 0.8386 | 3.7h |
| SearchQA | FULL (baseline) | 1017 | 40/40 | - | 38 | 69.88M | 51.82M | 0.8486 | 0.8536 | 2.7h |
| SearchQA | AGG rho=0.75 | 1017 | 30/40 | 30 | 7 | 30.85M (55.9%) | 17.25M (66.7%) | 0.8464 | 0.8450 | 2.6h |
| SearchQA | AGG rho=0.50 | 1017L | 20/40 | 20 | 14 | 19.28M (72.4%) | 11.98M (76.9%) | 0.8429 | 0.8429 | 1.8h |
| TriviaQA | ES (dev early stop, b=4) | 1017 | 160/160 | - | 97 | 99.14M (54.0%) | 88.08M (56.6%) | 0.8850 | 0.8970 | 8.0h |
| TriviaQA | FULL (baseline) | 1017 | 160/160 | - | 81 | 215.61M | 202.87M | 0.8910 | 0.8920 | 7.4h |
| TriviaQA | AGG rho=0.75 | 1017L | 120/160 | 120 | 62 | 90.52M (58.0%) | 78.36M (61.4%) | 0.8930 | 0.8960 | 5.4h |
| TriviaQA | AGG rho=0.50 | 1017L | 80/160 | 80 | 12 | 51.26M (76.2%) | 43.21M (78.7%) | 0.8830 | 0.8770 | 4.0h |
| HotpotQA | ES (dev early stop, b=4) | 1017 | 160/160 | - | 79 | 160.50M (28.6%) | 145.94M (31.6%) | 0.6780 | 0.6830 | 21.4h |
| HotpotQA | FULL (baseline) | 1017 | 160/160 | - | 5 | 224.63M | 213.35M | 0.6760 | 0.6780 | 14.6h |
| HotpotQA | AGG rho=0.75 | 1017L | 120/160 | 120 | 110 | 149.01M (33.7%) | 139.24M (34.7%) | 0.6860 | 0.6860 | 15.7h |
| HotpotQA | AGG rho=0.50 | 1017L | 80/160 | 80 | 70 | 72.27M (67.8%) | 65.86M (69.1%) | 0.6730 | 0.6730 | 11.5h |
| BIRD | ES (dev early stop, b=4) | 1017 | 84/84 | - | 63 | 136.43M (39.4%) | 120.89M (42.2%) | 0.7180 | 0.7380 | 23.6h |
| BIRD | FULL (baseline) | 1017 | 84/84 | - | 45 | 225.14M | 209.21M | 0.7100 | 0.7000 | 11.4h |
| BIRD | AGG rho=0.75 | 1017L | 63/84 | 63 | 37 | 93.73M (58.4%) | 80.99M (61.3%) | 0.7140 | 0.7140 | 16.8h |
| BIRD | AGG rho=0.50 | 1017L | 42/84 | 42 | 38 | 52.38M (76.7%) | 46.47M (77.8%) | 0.6820 | 0.6820 | 12.7h |

### rho comparison (aggregated from the table above)

All eight AGG runs stopped exactly at `ceil(rho * total_steps)` (30/120/80/63
for rho=0.75 and 20/80/42 for rho=0.50): in every case the data rule had already
fired well before the threshold, so rho alone decided the stop step.

Savings vs the matching FULL run, and test accuracy of the best-on-dev skill:

| bench | rho=0.75 total save | rho=0.75 train+dev save | rho=0.75 test best | rho=0.50 total save | rho=0.50 train+dev save | rho=0.50 test best |
|---|---|---|---|---|---|---|
| SearchQA | 55.9% | 66.7% | 0.8464 (FULL -0.21 pt) | 72.4% | 76.9% | 0.8429 (FULL -0.57 pt) |
| TriviaQA | 58.0% | 61.4% | 0.8930 (FULL +0.20 pt) | 76.2% | 78.7% | 0.8830 (FULL -0.80 pt) |
| HotpotQA | 33.7% | 34.7% | 0.6860 (FULL +1.00 pt) | 67.8% | 69.1% | 0.6730 (FULL -0.30 pt) |
| BIRD | 58.4% | 61.3% | 0.7140 (FULL +0.40 pt) | 76.7% | 77.8% | 0.6820 (FULL -2.80 pt) |

Paired per-item comparison of the rho=0.50 best skill against the rho=0.75 best
skill (discordant items only, from `test_eval/results.jsonl`):

| bench | items | rho=0.50 better | rho=0.75 better | net |
|---|---|---|---|---|
| SearchQA | 1,400 | 27 | 32 | -5 (-0.36 pt) |
| TriviaQA | 1,000 | 9 | 19 | -10 (-1.00 pt) |
| HotpotQA | 1,000 | 25 | 38 | -13 (-1.30 pt) |
| BIRD | 500 | 14 | 30 | -16 (-3.20 pt) |

Reading: rho=0.75 lands within +/-1 pt of FULL on all four benchmarks (one below,
three above). rho=0.50 buys another 30-52% of the remaining tokens and is within
noise on SearchQA (-0.57 pt) but loses 0.8-3.2 pt on the other three. All of these
are single runs; the starting-point noise measured on one test split was
0.29-1.00 pt, so the smaller gaps are not resolved.

Notes on the numbers:

- `total tokens` is `summary.json → token_summary._total.total_tokens`: every model
  call in the run, including the three test evaluations and the final dev
  re-evaluation. `train+dev tokens` sums the per-step `tokens` recorded in
  `history.json`, i.e. training steps only. The difference between them is the
  fixed evaluation cost (5.0%-25.8% of a run depending on the benchmark).
- Wall-clock differs from token savings because the two benches differ in
  per-item cost; HotpotQA's ES run took longer than its FULL run (21.4h vs 14.6h)
  because early stopping evaluates the *hardest* dev items first and those are
  the most expensive ones.
- The ES arm and the AGG arms are separate training runs with independent
  sampling, so their test scores differ by more than the early-stop flags alone
  would explain. Sampling noise was measured two ways: (a) three SearchQA runs
  (2026-11-11/12, `deepseek-v4.1-flash-0910`) from the identical initial skill
  scored 0.7671 / 0.7600 / 0.7571 on the same 1,400 items (0.29-1.00 pt of
  purely sampling-driven spread); (b) across the 16 runs here, the *test
  baseline of the unchanged initial skill* itself ranges 0.7421-0.7521
  (SearchQA), 0.8230-0.8330 (TriviaQA), 0.6030-0.6260 (HotpotQA) and
  0.6720-0.6940 (BIRD). Any table difference smaller than that range is not
  resolved by a single run.

### Per-run commands (exact `out_root` values)

Each run is the shared recipe with its **[var] early-stop flags**, its
**[var] benchmark config**, and this `out_root`. These are the actual `env.out_root` values, so re-running them
would overwrite the existing results — change the timestamp when re-running.

```bash
# SearchQA — ES / FULL (2026-11-18, deepseek-v4.1-flash-1017/huoshan/sfc)
env.out_root=outputs/skillopt_searchqa_deepseek-v4-1-flash-huoshan-sfc_20261118_200115_earlystop_b4
env.out_root=outputs/skillopt_searchqa_deepseek-v4-1-flash-huoshan-sfc_20261118_200115_fullval
# SearchQA — AGG rho=0.75 / rho=0.50
env.out_root=outputs/skillopt_searchqa_deepseek-v4.1-flash-1017_20261119_211735_agg_b4_rho075
env.out_root=outputs/skillopt_searchqa_deepseek-v4.1-flash-1017L_20261120_002105_agg_b4_rho050

# TriviaQA — ES / FULL (2026-11-18)
env.out_root=outputs/skillopt_triviaqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_earlystop_b4
env.out_root=outputs/skillopt_triviaqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_fullval
# TriviaQA — AGG rho=0.75 / rho=0.50
env.out_root=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
env.out_root=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050

# HotpotQA — ES / FULL (2026-11-18)
env.out_root=outputs/skillopt_hotpotqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_earlystop_b4
env.out_root=outputs/skillopt_hotpotqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_fullval
# HotpotQA — AGG rho=0.75 / rho=0.50
env.out_root=outputs/skillopt_hotpotqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
env.out_root=outputs/skillopt_hotpotqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050

# BIRD — ES / FULL (2026-11-18)
env.out_root=outputs/skillopt_bird_deepseek-v4.1-flash-1017_20261118_200644_earlystop_b4
env.out_root=outputs/skillopt_bird_deepseek-v4.1-flash-1017_20261118_073747_fullval
# BIRD — AGG rho=0.75 / rho=0.50
env.out_root=outputs/skillopt_bird_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
env.out_root=outputs/skillopt_bird_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050
```

### Where the evidence for each claim lives

| claim | file |
|---|---|
| which step each AGG run stopped at, and why | `outputs/<run>/summary.json → train_early_stop` (`stopped`, `stop_step`, `planned_steps`, `threshold_step`, `final_state`) |
| per-step `z`, cusum, flat counter | `outputs/<run>/history.json[*].train_early_stop` (`z`, `d`, `u`, `n`, `partial`, `state`) |
| how many dev items early stop actually evaluated | `outputs/<run>/history.json[*].selection_early_stop.n_evaluated` / `.n_total` |
| per-item dev results and the final test scores | `outputs/<run>/steps/step_*/selection_eval/results.jsonl`, `test_eval{,_baseline,_final}/results.jsonl` |
| per-item test results for best and final skills | `outputs/<run>/test_eval/results.jsonl`, `outputs/<run>/test_eval_final/results.jsonl` |

### Reproducing a result end to end

```bash
# 1. materialize the splits (see above), then
# 2. run the arm with the shared recipe and the arm's flags
# 3. check the early stop fired as expected
python - <<'PY'
import json
s = json.load(open("outputs/<run>/summary.json"))
print(s["train_early_stop"])
PY
# 4. compare with its FULL partner
python - <<'PY'
import json
for r in ("<full run>", "<agg run>"):
    s = json.load(open(f"outputs/{r}/summary.json"))
    print(r, s["token_summary"]["_total"]["total_tokens"], s["test_hard"], s["final_test_hard"])
PY
```

## TriviaQA、HotpotQA、BIRD：四个原版方法的 CPU 启动命令

2026-11-24 批次 `20261124-full-w12-r1` 使用固定划分和各方法的 FULL 默认训练流程。TriviaQA 和 HotpotQA 各为 1,600 / 200 / 1,000 题，BIRD 为 834 / 200 / 500 题。答题 worker 为 12，target 和 optimizer 的生成上限均为 131,072。SkillGen 额外使用 SiliconFlow 的 BAAI/bge-m3。四个仓库各自运行本仓库的程序。

从 Mac 执行 `ssh cpu`，在 CPU 的 Bash 中输入并导出两项凭据。已导出时可跳过这一步。

```bash
read -rsp 'TokenHub API key: ' OPENAI_COMPATIBLE_API_KEY; echo; export OPENAI_COMPATIBLE_API_KEY
read -rsp 'SiliconFlow embedding key: ' EMBEDDING_API_KEY; echo; export EMBEDDING_API_KEY
```

旧批次 `20261124-full-w12-r1` 的 TriviaQA/SkillGen 和 TriviaQA/SkillLens 已跑完，各有 1,000 条最终 test 结果。两个结果仍在旧批次的 `triviaqa/{skillgen,skilllens}/results/`。首次批次与 Lite 工作目录修复的启动记录分别见 Git 提交 `3ea1f36`、`d2886b8`。

默认的完整实验（`FULL12_MODE=all`）是 4 个方法各跑 TriviaQA、HotpotQA、BIRD，共 12 组。每组使用独立 tmux 并行运行，答题并发为每组 12。默认批次和各任务的结果目录名均带模型部署名（斜杠替换为连字符）和北京时间批次启动时间戳。历史补跑模式 `ten` 跳过当时已经完成的两组 TriviaQA，`lite-retry` 只重试三个失败的 Lite 任务。重复运行时设置新的 `FULL12_BATCH` 和 `FULL12_TMUX_PREFIX`。

```bash
# CPU parallel launch (4 methods x 3 benchmarks)
(
  set -euo pipefail
  umask 077
  : "${OPENAI_COMPATIBLE_API_KEY:?export the TokenHub key first}"
  export OPENAI_COMPATIBLE_API_KEY
  mode=${FULL12_MODE:-all}
  case "$mode" in
    all|ten) : "${EMBEDDING_API_KEY:?export the SiliconFlow key first}"; export EMBEDDING_API_KEY ;;
    lite-retry) ;;
    *) echo "Invalid FULL12_MODE: $mode" >&2; exit 1 ;;
  esac
  base=/mnt/sdd3/xuancheng/code/github
  export OPENAI_COMPATIBLE_MODEL=deepseek-v4.1-flash-1017/huoshan_L/sfc
  default_batch=20261124-full-w12-parallel-r2
  default_prefix=full12p
  if [[ "$mode" == all ]]; then
    stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
    model_tag=${OPENAI_COMPATIBLE_MODEL//\//-}
    default_batch="full-w12_${model_tag}_${stamp}"
    default_prefix="full12all-$stamp"
  fi
  batch_name=${FULL12_BATCH:-$default_batch}
  legacy_batch="$HOME/fixed-benchmark-runs/$batch_name"
  declare -A bench_dirs
  for bench in triviaqa hotpotqa bird; do
    if [[ "$mode" == all ]]; then
      bench_dirs[$bench]="$HOME/${bench}-original-runs/$batch_name"
    else
      bench_dirs[$bench]="$legacy_batch/$bench"
    fi
  done
  prefix=${FULL12_TMUX_PREFIX:-$default_prefix}
  py="$HOME/miniconda3/envs/rdagent/bin/python"
  evo_py="$HOME/miniconda3/bin/python"
  export OPENAI_COMPATIBLE_BASE_URL=https://tokenhub.sensetime.com/v1
  export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072 OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export SKILLOPT_WORKERS=12 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1/embeddings EMBEDDING_MODEL=BAAI/bge-m3
  export BIRD_DB_ROOT="$base/bird-text-to-sql-260820/data_dev/dev_databases"
  export PATH="$HOME/.opencode/bin:$PATH" OPENCODE_DISABLE_AUTOUPDATE=true OPENCODE_DISABLE_MODELS_FETCH=true
  unset TARGET_OPENAI_COMPATIBLE_MODEL OPTIMIZER_OPENAI_COMPATIBLE_MODEL SKILLOPT_LITE_TARGET_MODEL
  unset TARGET_OPENAI_COMPATIBLE_BASE_URL OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL
  unset TARGET_OPENAI_COMPATIBLE_API_KEY OPTIMIZER_OPENAI_COMPATIBLE_API_KEY

  declare -A repos=([skillgen]=SkillGen [skilllens]=SkillLens [skillopt-lite]=SkillOpt-Lite [evoskill]=EvoSkill)
  declare -A revs=([skillgen]=68f04e3 [skilllens]=8396f7a [skillopt-lite]=8c37ea3 [evoskill]=32a8640)
  if [[ "$mode" == all ]]; then revs[skillopt-lite]=fc34dd5; fi
  jobs=()
  for bench in triviaqa hotpotqa bird; do
    for method in skillgen skillopt-lite skilllens evoskill; do
      if [[ "$mode" == ten && "$bench" == triviaqa && ( "$method" == skillgen || "$method" == skilllens ) ]]; then continue; fi
      if [[ "$mode" == lite-retry && "$method" != skillopt-lite ]]; then continue; fi
      jobs+=("$bench $method")
    done
  done
  suffix=
  if [[ "$mode" == lite-retry ]]; then
    suffix=-attempt2
    test -d "$legacy_batch"
  fi
  directory_suffix=$suffix
  if [[ "$mode" == all ]]; then directory_suffix="_${model_tag}_${stamp}"; fi
  command -v tmux >/dev/null
  command -v opencode >/dev/null
  test -x "$py"
  test -x "$evo_py"
  for method in "${!repos[@]}"; do
    test "$(git -C "$base/${repos[$method]}" rev-parse --short=7 HEAD)" = "${revs[$method]}"
  done
  for spec in "${jobs[@]}"; do
    read -r bench method <<< "$spec"
    if tmux -L "$prefix-$bench-$method$suffix" list-sessions >/dev/null 2>&1; then
      echo "Existing tmux session: $prefix-$bench-$method$suffix" >&2
      exit 1
    fi
    test ! -e "${bench_dirs[$bench]}/$method$directory_suffix"
    if [[ "$mode" == lite-retry ]]; then
      test -s "${bench_dirs[$bench]}/$method/exit.code"
      test "$(cat "${bench_dirs[$bench]}/$method/exit.code")" != 0
      if tmux -L "$prefix-$bench-$method" has-session -t "$prefix-$bench-$method" 2>/dev/null; then
        echo "First attempt still running: $bench/$method" >&2; exit 1
      fi
    fi
  done
  if [[ "$mode" == all ]]; then
    for dir in "${bench_dirs[@]}"; do test ! -e "$dir"; done
    for dir in "${bench_dirs[@]}"; do mkdir -p "$(dirname "$dir")"; mkdir "$dir"; done
  elif [[ "$mode" == ten ]]; then
    mkdir -p "$(dirname "$legacy_batch")"
    mkdir "$legacy_batch"
  fi

  launch() (
    set -euo pipefail
    bench=$1; method=$2
    repo="$base/${repos[$method]}"
    session="$prefix-$bench-$method$suffix"
    split="$base/SkillOpt/data/${bench}_split"
    export FULL12_OUT="${bench_dirs[$bench]}/$method$directory_suffix" FULL12_REV="${revs[$method]}"
    mkdir -p "${bench_dirs[$bench]}"
    mkdir "$FULL12_OUT"
    if [[ "$method" != skillgen ]]; then unset EMBEDDING_API_KEY; fi
    case "$method" in
      skillgen)
        cmd=("$py" -B -u -m benchmarks.searchqa --benchmark "$bench" --config "$repo/config.yaml"
             --split-dir "$split" --output "$FULL12_OUT/results")
        ;;
      skilllens)
        cmd=("$py" -B -u -m skilllens.searchqa --benchmark "$bench" --split-dir "$split"
             --extract-config "$repo/configs/examples/seal0_parallel.yaml" --provider openai --api-style chat
             --workers "$SKILLOPT_WORKERS" --target-model "$OPENAI_COMPATIBLE_MODEL"
             --extract-model "$OPENAI_COMPATIBLE_MODEL" --output "$FULL12_OUT/results")
        ;;
      skillopt-lite)
        export SKILLOPT_AUTH_MODE=openai_compatible SKILLOPT_LITE_PYTHON="$py"
        export XDG_DATA_HOME="$FULL12_OUT/opencode-data" XDG_STATE_HOME="$FULL12_OUT/opencode-state"
        export SKILLOPT_DONE_FILE="$FULL12_OUT/phase-notifications.log"
        export "${bench^^}_SPLIT_DIR=$split"
        cmd=("$py" -B -u copilot_example/searchqa/opencode_loop.py --benchmark "$bench"
             --rounds 3 --batch 20 --run-dir "$FULL12_OUT/host")
        ;;
      evoskill)
        export PYTHONPATH="$HOME/.cache/uv/archive-v0/Xgr_JH5lu1epaTUF"
        GIT_AUTHOR_NAME=$(git -C "$repo" config --get user.name)
        GIT_AUTHOR_EMAIL=$(git -C "$repo" config --get user.email)
        : "${GIT_AUTHOR_NAME:?missing Git author name}" "${GIT_AUTHOR_EMAIL:?missing Git author email}"
        export GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL
        export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
        cmd=("$evo_py" -B -u examples/searchqa/run.py --benchmark "$bench" --harness openai-compatible
             --model "$OPENAI_COMPATIBLE_MODEL" --workers "$SKILLOPT_WORKERS"
             --split-dir "$split" --work-dir "$FULL12_OUT/workspace")
        ;;
    esac
    tmux -L "$session" -f /dev/null new-session -d -s "$session" -c "$repo" bash -c '
      set -euo pipefail
      umask 077
      exec > >(tee -a "$FULL12_OUT/console.log") 2>&1
      finish() { rc=$?; printf "%s\n" "$rc" > "$FULL12_OUT/exit.code"; date -Is > "$FULL12_OUT/finished.at"; }
      trap finish EXIT
      test "$(git rev-parse --short=7 HEAD)" = "$FULL12_REV"
      date -Is | tee "$FULL12_OUT/started.at"
      printf "repo=%s commit=%s model=%s workers=%s\n" "$PWD" "$(git rev-parse HEAD)" "$OPENAI_COMPATIBLE_MODEL" "$SKILLOPT_WORKERS"
      printf "argv:"; printf " %q" "$@"; printf "\n"
      "$@"
    ' _ "${cmd[@]}"
    printf "Launched %s -> %s\n" "$session" "$FULL12_OUT"
  )
  for spec in "${jobs[@]}"; do
    read -r bench method <<< "$spec"
    launch "$bench" "$method"
  done
)
```

新完整批次按 benchmark 归档，与 `~/searchqa-original-runs/` 并列。三个根目录为 `~/triviaqa-original-runs/`、`~/hotpotqa-original-runs/` 和 `~/bird-original-runs/`。每个根目录内使用 `full-w12_<模型>_<YYYYMMDD_HHMMSS>/<method>_<模型>_<YYYYMMDD_HHMMSS>/`，12 组共用一次生成的北京时间批次时间戳。每组实际启动时间见 `started.at`，完整模型名与参数见 `console.log`。结束后查看 `exit.code` 和 test 汇总。连接会话时使用启动输出中的名称：`tmux -L "$session" attach -t "$session"`。

新 FULL 使用的 Lite 提交为 `fc34dd5`。其隔离宿主预建 `workspace/.skillopt/phase-logs/`，并给优化器提供在此写入阶段日志、退出标记的命令。

上一批（2026-11-25 00:26:51，北京时间）使用提交 `93a2d24` 的命令，模型为 `deepseek-v4.1-flash-1017/huoshan_L/sfc`。该批现有路径为 `/mnt/sdd3/xuancheng/fixed-benchmark-runs/full-w12-all-r1/<bench>/<method>/`，会话前缀为 `full12all`。

并行批次首次调度使用提交 `d34d2ee` 的启动命令。三组 Lite 首次尝试在首轮 dev 前退出，原始日志保存在 `<bench>/skillopt-lite/`。补跑时在原批次的 CPU shell 设置 `export FULL12_MODE=lite-retry`，仅提供 TokenHub key，然后执行上面完整的启动块。三组修复版 Lite 立即并行，使用 `<bench>/skillopt-lite-attempt2/` 和同名后缀的 tmux；修复版 `8c37ea3` 在各自 host 中准备初始 skill 和只含 Git 跟踪源码的阶段运行文件，先执行原版初始 dev、最佳快照和 seed=1 的首批 train，然后由 OpenCode 接续三轮优化。成功以完整逐题 test、汇总文件和退出码共同确认。复现十组全新运行时使用 `FULL12_MODE=ten`、新的批次和会话前缀。

| 方法 | 本批每组目录内的结果位置 |
|---|---|
| SkillGen | `results/summary.json`、`results/baseline.jsonl`，部署候选后另有 `results/skill.jsonl` |
| SkillOpt-Lite | `host/workspace/.skillopt/_eval_run/test_*/eval_summary.json` 和同目录 `results.jsonl` |
| SkillLens | `results/test/eval_summary.json` 和 `results/test/results.jsonl` |
| EvoSkill | `workspace/.evoskill/test_summary.json` 和 `workspace/.evoskill/test_results.jsonl` |

## CPU 实验结果备份清单

以下绝对路径位于 `ssh cpu` 服务器，最近核对日期为 2026-11-24。备份整目录时请包含隐藏文件。SkillOpt 每个运行目录都包含 `summary.json`、`history.json` 和三份逐题 test 结果：`test_eval_baseline/`（训练前）、`test_eval/`（dev 选出的最佳 skill）、`test_eval_final/`（最后一步）。

**SkillOpt-Lite 的日志目录和实际工作区都要备份。SkillGen 重跑的最终备份以 `exit.status` 为 0 且 `test/summary.json` 已写入为准。**

| 序号 | 方法 / Benchmark | 配置或用途 | CPU 上的绝对路径 |
|---:|---|---|---|
| 1 | SkillOpt / SearchQA | 完整训练 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_searchqa_deepseek-v4-1-flash-huoshan-sfc_20261118_200115_fullval/` |
| 2 | SkillOpt / SearchQA | 温和早停 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_searchqa_deepseek-v4-1-flash-huoshan-sfc_20261118_200115_earlystop_b4/` |
| 3 | SkillOpt / SearchQA | 温和＋激进早停，ρ=0.75 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_searchqa_deepseek-v4.1-flash-1017_20261119_211735_agg_b4_rho075/` |
| 4 | SkillOpt / SearchQA | 温和＋激进早停，ρ=0.50 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_searchqa_deepseek-v4.1-flash-1017L_20261120_002105_agg_b4_rho050/` |
| 5 | SkillOpt / TriviaQA | 完整训练 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_fullval/` |
| 6 | SkillOpt / TriviaQA | 温和早停 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_earlystop_b4/` |
| 7 | SkillOpt / TriviaQA | 温和＋激进早停，ρ=0.75 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075/` |
| 8 | SkillOpt / TriviaQA | 温和＋激进早停，ρ=0.50 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050/` |
| 9 | SkillOpt / HotpotQA | 完整训练 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_hotpotqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_fullval/` |
| 10 | SkillOpt / HotpotQA | 温和早停 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_hotpotqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_earlystop_b4/` |
| 11 | SkillOpt / HotpotQA | 温和＋激进早停，ρ=0.75 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_hotpotqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075/` |
| 12 | SkillOpt / HotpotQA | 温和＋激进早停，ρ=0.50 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_hotpotqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050/` |
| 13 | SkillOpt / BIRD | 完整训练 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_bird_deepseek-v4.1-flash-1017_20261118_073747_fullval/` |
| 14 | SkillOpt / BIRD | 温和早停 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_bird_deepseek-v4.1-flash-1017_20261118_200644_earlystop_b4/` |
| 15 | SkillOpt / BIRD | 温和＋激进早停，ρ=0.75 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_bird_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075/` |
| 16 | SkillOpt / BIRD | 温和＋激进早停，ρ=0.50 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_bird_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050/` |
| 17 | SkillGen / SearchQA | 从头重跑。训练轨迹、候选 skill 和日志在此，训练前后 test 对照汇总写入 `test/summary.json` | `/mnt/sdd3/xuancheng/searchqa-original-runs/20261124-r2/skillgen/` |
| 18 | SkillGen / SearchQA | 首次运行因限流中断，保留了初始训练轨迹、日志和退出码 | `/mnt/sdd3/xuancheng/searchqa-original-runs/20261124-r1/skillgen/` |
| 19 | SkillLens / SearchQA | 已完成。含 `results/train/`、`results/val/`、`results/test/`、提炼记录和最终 `results/skill.md` | `/mnt/sdd3/xuancheng/searchqa-original-runs/20261124-r1/skilllens/` |
| 20 | SkillOpt-Lite / SearchQA | 已完成。启动日志、退出码和指向下一行的 `workspace` 符号链接 | `/mnt/sdd3/xuancheng/searchqa-original-runs/20261124-r1/skillopt-lite/` |
| 21 | SkillOpt-Lite / SearchQA | 实际工作区。含 `skill.md`、`.skillopt/history/` 和逐题结果，最终 test 在 `.skillopt/_eval_run/test_lgalkkoj/` | `/mnt/sdd3/xuancheng/code/github/SkillOpt-Lite/copilot_example/searchqa/workspaces/deepseek-v4.1-flash-1017-huoshan_L-sfc/` |
| 22 | EvoSkill / SearchQA | 已完成的第二次运行。保留隐藏目录，包括 `workspace/.git/` 的候选版本、`workspace/.claude/skills/` 的 skill 和 `workspace/.evoskill/` 的训练与 test 结果 | `/mnt/sdd3/xuancheng/searchqa-original-runs/20261124-r1/evoskill-attempt2/` |
| 23 | EvoSkill / SearchQA | 首次运行在初始化时退出，含日志和退出码 | `/mnt/sdd3/xuancheng/searchqa-original-runs/20261124-r1/evoskill/` |
| 24 | 输入 / SearchQA | 五个方法共用的 400 道 train、200 道 dev、1,400 道 test 及固定题目清单 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split/` |
| 25 | 输入 / TriviaQA | 固定 train、dev、test 题及清单 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/triviaqa_split/` |
| 26 | 输入 / HotpotQA | 固定 train、dev、test 题及清单 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/hotpotqa_split/` |
| 27 | 输入 / BIRD | 固定 train、dev、test 题及清单 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/bird_split/` |
| 28 | 输入 / BIRD | 执行和评测 SQL 用的数据库，与 BIRD 题目一同备份 | `/mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/data_dev/dev_databases/` |
| 29 | SkillOpt-Lite / OpenCode | 可选。需要原始优化对话和调用用量时，从共享库导出本次会话 `ses_df5a18fe6ffeEKY7k4Nqr5oaPW` | `/mnt/sdd3/xuancheng/.local/share/opencode/opencode.db` |

### 首次有效运行结果目录（批次 `20261125_004054`）

下表记录四个 baseline 在 TriviaQA、HotpotQA 和 BIRD 上的 12 组完整训练结果。已在 CPU 服务器逐项核实目录存在、退出码为 `0`，且最终 test 汇总分别覆盖 1,000、1,000 和 500 题。

其余 20 组首次有效结果见上方备份清单：第 1–16 项为 SkillOpt 的四种配置，第 17、19、20–21、22 项为四个 baseline 的 SearchQA 结果，其中第 20–21 项对应同一次 SkillOpt-Lite 运行。

| Benchmark | 方法 | CPU 上的绝对路径 |
|---|---|---|
| TriviaQA | SkillGen | `/mnt/sdd3/xuancheng/triviaqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| TriviaQA | SkillOpt-Lite | `/mnt/sdd3/xuancheng/triviaqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| TriviaQA | SkillLens | `/mnt/sdd3/xuancheng/triviaqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| TriviaQA | EvoSkill | `/mnt/sdd3/xuancheng/triviaqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| HotpotQA | SkillGen | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| HotpotQA | SkillOpt-Lite | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| HotpotQA | SkillLens | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| HotpotQA | EvoSkill | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| BIRD | SkillGen | `/mnt/sdd3/xuancheng/bird-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| BIRD | SkillOpt-Lite | `/mnt/sdd3/xuancheng/bird-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| BIRD | SkillLens | `/mnt/sdd3/xuancheng/bird-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |
| BIRD | EvoSkill | `/mnt/sdd3/xuancheng/bird-original-runs/full-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_004054/` |

### 四个 baseline 的第 2、3 次重复运行（批次 `20261125_043046`）

本批次使用 `deepseek-v4.1-flash-1017/huoshan_L/sfc`，每组答题并发 12。下表列出全部 32 组已完成运行在 CPU 上的绝对路径。SearchQA 第 2 次、BIRD 第 2 和第 3 次的 SkillOpt-Lite 补跑目录使用时间戳 `20261125_045615`。

| Benchmark | 方法 | 第几次运行 | CPU 上的绝对路径 |
|---|---|---:|---|
| SearchQA | SkillGen | 2 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| SearchQA | SkillGen | 3 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| SearchQA | SkillOpt-Lite | 2 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_045615/` |
| SearchQA | SkillOpt-Lite | 3 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite-attempt3_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043318/` |
| SearchQA | SkillLens | 2 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| SearchQA | SkillLens | 3 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| SearchQA | EvoSkill | 2 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| SearchQA | EvoSkill | 3 | `/mnt/sdd3/xuancheng/searchqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | SkillGen | 2 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | SkillGen | 3 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | SkillOpt-Lite | 2 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | SkillOpt-Lite | 3 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite-attempt2_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043408/` |
| TriviaQA | SkillLens | 2 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | SkillLens | 3 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | EvoSkill | 2 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| TriviaQA | EvoSkill | 3 | `/mnt/sdd3/xuancheng/triviaqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | SkillGen | 2 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | SkillGen | 3 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | SkillOpt-Lite | 2 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | SkillOpt-Lite | 3 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite-retry_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043502/` |
| HotpotQA | SkillLens | 2 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | SkillLens | 3 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | EvoSkill | 2 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| HotpotQA | EvoSkill | 3 | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| BIRD | SkillGen | 2 | `/mnt/sdd3/xuancheng/bird-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| BIRD | SkillGen | 3 | `/mnt/sdd3/xuancheng/bird-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillgen_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| BIRD | SkillOpt-Lite | 2 | `/mnt/sdd3/xuancheng/bird-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_045615/` |
| BIRD | SkillOpt-Lite | 3 | `/mnt/sdd3/xuancheng/bird-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skillopt-lite_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_045615/` |
| BIRD | SkillLens | 2 | `/mnt/sdd3/xuancheng/bird-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| BIRD | SkillLens | 3 | `/mnt/sdd3/xuancheng/bird-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/skilllens_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| BIRD | EvoSkill | 2 | `/mnt/sdd3/xuancheng/bird-original-runs/rep2-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |
| BIRD | EvoSkill | 3 | `/mnt/sdd3/xuancheng/bird-original-runs/rep3-w12_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/evoskill_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261125_043046/` |

## 四个 baseline 在四个 benchmark 上的三次完整运行

成本为训练＋dev 的 LLM tokens，排除 test 和 embedding。精度含所有固定 test 题。SD 为三次运行的样本标准差（n−1）。两列提升均以百分点表示，用未舍入的精度计算。SkillOpt 使用唯一一次完整训练的前测作固定参考，SkillGen 先按运行编号减去同次前测，再取三次差值的平均。SearchQA 首次运行的答题并发为 24，后两次为 12，其余三个 benchmark 为每组 12。

### SearchQA（1,400 题，EM）

| 方法 | 第 1 次 tokens / 精度 | 第 2 次 tokens / 精度 | 第 3 次 tokens / 精度 | tokens 均值 ± SD | 精度均值 ± SD（%） | 较 SkillOpt 前测 | 较 SkillGen 前测 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SkillOpt（训练前） | 0 / 74.79% | — | — | 0 | 74.79（1 次） | 0.00 | +7.86 |
| SkillGen（训练前） | 0 / 65.36% | 0 / 67.93% | 0 / 67.50% | 0 | 66.93 ± 1.38 | −7.86 | 0.00 |
| SkillGen | 2,518,901 / 78.86% | 2,503,545 / 80.21% | 2,523,676 / 79.86% | 2,515,374 ± 10,519 | 79.64 ± 0.70 | +4.86 | +12.71 |
| SkillOpt-Lite | 2,148,941 / 80.79% | 2,987,216 / 81.71% | 2,273,981 / 80.93% | 2,470,046 ± 452,225 | **81.14 ± 0.50** | +6.36 | +14.21 |
| SkillLens | 2,472,492 / 79.86% | 2,335,085 / 79.71% | 2,335,787 / 80.71% | **2,381,121 ± 79,130** | 80.10 ± 0.54 | +5.31 | +13.17 |
| EvoSkill | 7,010,456 / 82.14% | 6,220,302 / 75.93% | 6,662,135 / 80.79% | 6,630,964 ± 395,998 | 79.62 ± 3.27 | +4.83 | +12.69 |

### TriviaQA（1,000 题，EM）

| 方法 | 第 1 次 tokens / 精度 | 第 2 次 tokens / 精度 | 第 3 次 tokens / 精度 | tokens 均值 ± SD | 精度均值 ± SD（%） | 较 SkillOpt 前测 | 较 SkillGen 前测 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SkillOpt（训练前） | 0 / 82.40% | — | — | 0 | 82.40（1 次） | 0.00 | +10.67 |
| SkillGen（训练前） | 0 / 72.00% | 0 / 70.50% | 0 / 72.70% | 0 | 71.73 ± 1.12 | −10.67 | 0.00 |
| SkillGen | 6,150,489 / 85.40% | 6,190,215 / 81.00% | 6,182,474 / 86.20% | 6,174,393 ± 21,060 | 84.20 ± 2.80 | +1.80 | +12.47 |
| SkillOpt-Lite | 2,323,971 / 89.50% | 2,426,014 / 88.80% | 2,228,699 / 89.80% | **2,326,228 ± 98,677** | **89.37 ± 0.51** | +6.97 | +17.63 |
| SkillLens | 7,689,963 / 84.40% | 7,725,557 / 85.20% | 7,897,892 / 86.00% | 7,771,137 ± 111,206 | 85.20 ± 0.80 | +2.80 | +13.47 |
| EvoSkill | 15,600,116 / 88.50% | 15,667,077 / 88.40% | 19,915,305 / 89.10% | 17,060,833 ± 2,472,272 | 88.67 ± 0.38 | +6.27 | +16.93 |

### HotpotQA（1,000 题，EM）

| 方法 | 第 1 次 tokens / 精度 | 第 2 次 tokens / 精度 | 第 3 次 tokens / 精度 | tokens 均值 ± SD | 精度均值 ± SD（%） | 较 SkillOpt 前测 | 较 SkillGen 前测 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SkillOpt（训练前） | 0 / 61.50% | — | — | 0 | 61.50（1 次） | 0.00 | +14.13 |
| SkillGen（训练前） | 0 / 47.70% | 0 / 47.00% | 0 / 47.40% | 0 | 47.37 ± 0.35 | −14.13 | 0.00 |
| SkillGen | 8,080,727 / 63.90% | 7,965,777 / 65.00% | 7,949,889 / 65.70% | 7,998,798 ± 71,396 | 64.87 ± 0.91 | +3.37 | +17.50 |
| SkillOpt-Lite | 2,672,117 / 68.20% | 2,766,336 / 67.00% | 2,488,183 / 67.00% | **2,642,212 ± 141,467** | **67.40 ± 0.69** | +5.90 | +20.03 |
| SkillLens | 9,970,401 / 64.50% | 10,053,901 / 62.70% | 10,187,612 / 62.70% | 10,070,638 ± 109,568 | 63.30 ± 1.04 | +1.80 | +15.93 |
| EvoSkill | 12,915,802 / 66.40% | 12,169,812 / 66.40% | 14,382,661 / 68.70% | 13,156,092 ± 1,125,824 | 67.17 ± 1.33 | +5.67 | +19.80 |

### BIRD（500 题，EX）

| 方法 | 第 1 次 tokens / 精度 | 第 2 次 tokens / 精度 | 第 3 次 tokens / 精度 | tokens 均值 ± SD | 精度均值 ± SD（%） | 较 SkillOpt 前测 | 较 SkillGen 前测 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SkillOpt（训练前） | 0 / 69.00% | — | — | 0 | 69.00（1 次） | 0.00 | +1.60 |
| SkillGen（训练前） | 0 / 67.00% | 0 / 68.40% | 0 / 66.80% | 0 | 67.40 ± 0.87 | −1.60 | 0.00 |
| SkillGen | 17,822,881 / 67.20% | 14,017,967 / 70.00% | 14,310,759 / 67.80% | 15,383,869 ± 2,117,313 | **68.33 ± 1.47** | −0.67 | +0.93 |
| SkillOpt-Lite | 5,245,074 / 67.80% | 4,535,358 / 69.20% | 4,663,199 / 67.80% | **4,814,544 ± 378,290** | 68.27 ± 0.81 | −0.73 | +0.87 |
| SkillLens | 8,809,111 / 67.20% | 8,768,319 / 68.40% | 8,838,017 / 68.40% | 8,805,149 ± 35,018 | 68.00 ± 0.69 | −1.00 | +0.60 |
| EvoSkill | 9,118,459 / 65.20% | 10,590,778 / 65.20% | 14,141,648 / 68.80% | 11,283,628 ± 2,582,274 | 66.40 ± 2.08 | −2.60 | −1.00 |

## SkillOpt 第 2 轮复现命令（CPU 批次 `20261126_080455`）

2026-11-26 在 CPU 上以提交 `595285dde10ece3842a342179d6449de337b175c` 启动了 16 个独立 tmux。SearchQA、TriviaQA、HotpotQA 和 BIRD 各跑四组：完整训练、温和早停、温和＋激进 ρ=0.75、温和＋激进 ρ=0.50。每组从对应 benchmark 的初始 skill 和 CPU 上已有的固定 split 开始，使用同一模型做优化和答题。每组答题并发 24，温和早停的 dev 批大小为 4。两个角色的 `131072` 均为输出 token 上限，实际请求还受调用处的输出预算约束。

在本地运行 `ssh cpu`，然后在 CPU 的 Bash 中执行下面的命令块。代码使用本批次的 Python 环境、配置文件和训练参数；再次执行时自动生成新的北京时间戳，在首轮结果的同级目录创建新结果。清单最后一列是对应首轮目录名，用于在日志中记录来源。

```bash
(
  set -euo pipefail
  umask 077
  repo=/mnt/sdd3/xuancheng/code/github/SkillOpt
  cd "$repo"
  reference_rev=595285dde10ece3842a342179d6449de337b175c
  git diff --quiet "$reference_rev" -- scripts skillopt configs
  revision=$(git rev-parse HEAD)
  py="$repo/.venv/bin/python"
  test -x "$py"
  command -v tmux >/dev/null

  if [[ -z ${OPENAI_COMPATIBLE_API_KEY:-} ]]; then
    read -rsp 'TokenHub API key: ' OPENAI_COMPATIBLE_API_KEY
    echo
  fi
  : "${OPENAI_COMPATIBLE_API_KEY:?TokenHub API key required}"
  export OPENAI_COMPATIBLE_API_KEY
  # 与原批次相同，清除按角色设置的旧覆盖值，再设置两个角色的输出上限。
  for key in ${!OPTIMIZER_OPENAI_COMPATIBLE_@} ${!TARGET_OPENAI_COMPATIBLE_@}; do
    unset "$key"
  done
  export OPENAI_COMPATIBLE_BASE_URL=https://tokenhub.sensetime.com/v1
  export OPENAI_COMPATIBLE_MODEL=deepseek-v4.1-flash-1017/huoshan_L/sfc
  export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export SKILLOPT_WORKERS=24 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
  tag=${OPENAI_COMPATIBLE_MODEL//\//-}

  while read -r bench arm first_dir; do
    session="so2-$stamp-$bench-$arm"
    out="$repo/outputs/skillopt_${bench}_${tag}_${stamp}_rep2_${arm}"
    args=("$py" -B -u scripts/train.py --config "configs/$bench/default.yaml"
          --cfg-options env.workers=24 env.max_completion_tokens=131072
          model.backend=openai_compatible model.optimizer_backend=openai_compatible
          model.target_backend=openai_compatible "model.optimizer=$OPENAI_COMPATIBLE_MODEL"
          "model.target=$OPENAI_COMPATIBLE_MODEL" "env.out_root=$out")
    if [[ $arm != fullval ]]; then
      args+=(evaluation.selection_early_stop=true evaluation.selection_early_stop_batch=4)
    fi
    case "$arm" in
      agg_b4_rho075) args+=(evaluation.train_early_stop=true evaluation.train_early_stop_rho=0.75) ;;
      agg_b4_rho050) args+=(evaluation.train_early_stop=true evaluation.train_early_stop_rho=0.5) ;;
    esac
    if [[ $bench == searchqa && $arm == agg_b4_rho075 ]]; then
      args+=(env.eval-ignore-this=1)  # 保留该组首轮配置中的原字段
    fi

    mkdir "$out"  # 目录已存在时退出，保留既有结果
    export RUN_DIR="$out" FIRST_RUN="$repo/outputs/$first_dir" REVISION="$revision"
    tmux -L "$session" -f /dev/null new-session -d -s "$session" -c "$repo" bash -c '
      set -eu
      umask 077
      exec >>"$RUN_DIR/console.log" 2>&1
      finish() { rc=$?; printf "%s\n" "$rc" > "$RUN_DIR/exit.code"; date -Is > "$RUN_DIR/finished.at"; }
      trap finish EXIT
      date -Is | tee "$RUN_DIR/started.at"
      printf "first_run=%s\nrevision=%s\nworkers=%s\n" "$FIRST_RUN" "$REVISION" "$SKILLOPT_WORKERS"
      printf "argv:"; printf " %q" "$@"; printf "\n"
      "$@"
    ' _ "${args[@]}"
    printf '%s -> %s\n' "$session" "$out"
  done <<'RUNS'
searchqa fullval skillopt_searchqa_deepseek-v4-1-flash-huoshan-sfc_20261118_200115_fullval
searchqa earlystop_b4 skillopt_searchqa_deepseek-v4-1-flash-huoshan-sfc_20261118_200115_earlystop_b4
searchqa agg_b4_rho075 skillopt_searchqa_deepseek-v4.1-flash-1017_20261119_211735_agg_b4_rho075
searchqa agg_b4_rho050 skillopt_searchqa_deepseek-v4.1-flash-1017L_20261120_002105_agg_b4_rho050
triviaqa fullval skillopt_triviaqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_fullval
triviaqa earlystop_b4 skillopt_triviaqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_earlystop_b4
triviaqa agg_b4_rho075 skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
triviaqa agg_b4_rho050 skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050
hotpotqa fullval skillopt_hotpotqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_fullval
hotpotqa earlystop_b4 skillopt_hotpotqa_deepseek-v4-1-flash-huoshan-sfc_20261118_103658_earlystop_b4
hotpotqa agg_b4_rho075 skillopt_hotpotqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
hotpotqa agg_b4_rho050 skillopt_hotpotqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050
bird fullval skillopt_bird_deepseek-v4.1-flash-1017_20261118_073747_fullval
bird earlystop_b4 skillopt_bird_deepseek-v4.1-flash-1017_20261118_200644_earlystop_b4
bird agg_b4_rho075 skillopt_bird_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
bird agg_b4_rho050 skillopt_bird_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050
RUNS
)
```

原批次结果位于 `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/`。例如，SearchQA 完整训练的目录名为 `skillopt_searchqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_080455_rep2_fullval/`；对应会话可用 `tmux -L so2-20261126_080455-searchqa-fullval attach -t so2-20261126_080455-searchqa-fullval` 查看。各组的 `console.log` 保留实际 argv、首轮路径与代码版本，`config.json` 保留生效参数，`exit.code` 和 `summary.json` 用于核对完成状态。

## TriviaQA 二次进化首轮运行（2026-11-26，北京时间）

2026-11-26 17:09:26（UTC+8）在 CPU 启动两个并行 tmux 会话，使用代码提交 `dad88a8e00db060af2ce9bab84c26ff6320c6af2`。两组均于 17:09:27 创建结果目录。以下路径已在 CPU 上与各自的 `manifest.json` 核对。

| 配置 / tmux 会话 | 第一阶段来源绝对路径 | 本次二次进化结果绝对路径 | 初始最佳 dev | 每个子代编辑预算 |
|---|---|---|---:|---:|
| `rho050` | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050` | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_170927_evo2_rho050` | 174/200 | 3 |
| `rho075` | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075` | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_170927_evo2_rho075` | 178/200 | 2 |

每组只读自己的首轮轨迹，在 200 道 dev 题上验证。每组初始 5 个个体，使用 `matrix` 选供体，种子 42，最多 3 代，连续 2 代无人替换即停。生成和答题均使用归档模型 `deepseek-v4.1-flash-1017/huoshan_L/sfc`，单次请求的输出上限均为 131072。归档 worker 数为 24；每组依次评估子代，dev 早停每批最多并行 4 题。

在 Mac 上执行 `ssh cpu`，再在 CPU 的 Bash 中运行下面的命令即可复现。API key 在提示时输入。新运行会生成新的时间戳、会话和结果目录。

```bash
(
set -eu
umask 077
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
git diff --quiet dad88a8e00db060af2ce9bab84c26ff6320c6af2 -- skillopt skillopt_evolution
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
unset OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL TARGET_OPENAI_COMPATIBLE_BASE_URL
unset OPTIMIZER_OPENAI_COMPATIBLE_API_KEY TARGET_OPENAI_COMPATIBLE_API_KEY
read -rsp 'TokenHub API key: ' OPENAI_COMPATIBLE_API_KEY
echo
: "${OPENAI_COMPATIBLE_API_KEY:?TokenHub key required}"
export OPENAI_COMPATIBLE_API_KEY
source050=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_111321_agg_b4_rho050
source075=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
sock="trivia-evo2-$stamp"
for arm in rho050 rho075; do
  case "$arm" in
    rho050) src=$source050 ;;
    rho075) src=$source075 ;;
  esac
  tmux -L "$sock" -f /dev/null new-session -d -s "$arm" -c "$PWD" \
    "tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m skillopt_evolution.run --source '$src' --strategy matrix --generations 3 --patience 2 --seed 42"
done
echo "tmux socket=$sock"
tmux -L "$sock" list-sessions
)
```

本次会话可用 `tmux -L trivia-evo2-20261126_170926 attach -t rho050` 或 `-t rho075` 查看。各结果目录的 `generations/` 保存供体、编辑及逐批 dev 记录；`summary.json` 的 `incremental_usage` 按生成和验证列出输入、输出与总 token。中断后可以用 `.venv/bin/python -u -m skillopt_evolution.run --resume <本次二次进化结果绝对路径>` 续跑。

### 同批 TriviaQA 的自动 test 评测（2026-11-26，北京时间）

当前这两个已有运行各自使用独立的收尾进程，等待对应的 `summary.json` 标记为 complete，核对并冻结二次进化选定的 skill，然后使用该运行的答题模型、131072 输出上限和 24 个 workers 跑固定 1,000 道 test。即使最终 skill 与第一阶段相同，也进行一次新推理。每组结果在上表对应的结果目录下的 `test/`，可查看 `status.json`、`manifest.json`、逐题 `results.jsonl` 和最终 `summary.json`（EM、F1、失败数、单独的 test 输入/输出 token 及相对第一阶段的变化）。

在 CPU 仓库根目录，这批任务的挂接命令如下。已有 tmux 服务端继承了本批的模型凭据。更换服务器或新开 shell 时需设置同一服务的 URL 和 key。

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
sock=trivia-evo2-20261126_170926
for arm in rho050 rho075; do
  dir="$PWD/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_170927_evo2_$arm"
  tmux -L "$sock" new-session -d -s "test-$arm" -c "$PWD" \
    "tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m scripts.evolution_test.run --evolution-dir '$dir'"
done
```

今后新建一组 TriviaQA 运行，使用 `.venv/bin/python -u -m scripts.evolution_test.pipeline --source <第一阶段目录> --strategy matrix`，进化进程正常结束后自动评估该次运行的最终 skill。若 test 被中断，可单独用 `.venv/bin/python -u -m scripts.evolution_test.run --evolution-dir <该次二次进化目录>` 续评；已经成功作答的题直接复用。

### TriviaQA `p=0.75` 固定供体提示词对照（2026-11-26，北京时间）

17:57:28 在 CPU 的独立 tmux 会话 `prompt-replay-rho075-20261126_175728` 启动，运行提交为 `5387d4c1d25e6cfffd6cf23f1da3d377aba7ded2`。输入为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_170927_evo2_rho075`，本次实际输出为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_175731_096490_evo2_prompt_replay_rho075`。

在 CPU 仓库根目录、同一 TokenHub API 环境下，用以下命令复现。新运行会创建同级的新时间戳目录。固定 10 个位置的父本、供体、dev 题序及目标/反例来自旧运行。结果在新目录的 `summary.json`，按实际生成、明确跳过及固定分母分别统计；每个位置的 `comparison.json` 保留答案、分数、成本和来源。

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
prior=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_170927_evo2_rho075
.venv/bin/python -B -u -m skillopt_evolution.replay_prompt --prior-run "$prior"
```

上述固定供体对照已按要求停止，保留已有日志。下一组从第一阶段独立启动完整的第二阶段。

### TriviaQA 新提示词完整二次进化，p=0.75（2026-11-26，北京时间）

18:09:51 在 CPU 通过以下命令启动，运行提交为 `d8fc4c263954a30645faf02c38b85ce55ecd3211`。复用首轮 120 步历史，五个初始个体的 dev 正确数分别为 178、177、176、176、175（共 200 题）。每代重新选供体，子代胜过父本即可进入下一代。最多 3 代，连续 2 代无人替换则提前结束。进化正常结束后，pipeline 自动用最终 dev best 评测 1,000 道固定 test 题。

- 第一阶段来源：`/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075`
- 第二阶段实际结果：`/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261126_180954_evo2_rho075`。其中 `summary.json` 记录 dev 结果和进化成本，`test/summary.json` 记录最终 test EM、F1 和推理成本。
- tmux socket 为 `trivia-evo2-20261126_170926`，会话为 `full-newprompt-rho075-20261126_180951`，继承已有模型环境。

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
source075=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
sock=trivia-evo2-20261126_170926
session="full-newprompt-rho075-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
tmux -L "$sock" new-session -d -s "$session" -c "$PWD" \
  "umask 077; tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m scripts.evolution_test.pipeline --source '$source075' --strategy matrix --generations 3 --patience 2 --seed 42"
```

### TriviaQA 双成功供体完整二次进化，p=0.75（2026-11-27，北京时间）

CPU 于 01:20:19 从 Git 提交 `822c35ee100145fdafe88850a30908291d37a41c` 启动完整二次进化。来源为首轮 120 步归档，五个父本 dev 得分为 178、177、176、176、175（共 200 题）。本次 A、B 必须共同答对 X 的错题；生成器读取当时的原始文段和实际可见作答，引用 A/B 共同规则后与 X 做差分。不合适的供体和重复文本触发补位，每个完成的代必须有 5 个不同的新子代实际完成 dev 选优。种子 42，最多 3 代，连续 2 个完成的代无人超过父本时停止。进化成功后同一 pipeline 自动使用最终 best 评固定 1,000 道 test。

| 项目 | 已核对的 CPU 路径或标识 |
|---|---|
| 第一阶段来源 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075` |
| 本次第二阶段 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261127_012020_evo2_rho075` |
| tmux | socket `trivia-evo2-20261126_170926`，会话 `dual-success-rho075-20261127_012019` |

在 CPU 仓库根目录使用同一模型服务环境复现。程序为新运行分配新的时间戳，输出上限为 131072。进化成本记在结果目录的 `summary.json`；最终 EM、F1 和单独的 test token 成本记在 `test/summary.json`。

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
source075=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
sock=trivia-evo2-20261126_170926
session="dual-success-rho075-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
tmux -L "$sock" new-session -d -s "$session" -c "$PWD" \
  "umask 077; tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m scripts.evolution_test.pipeline --source '$source075' --strategy matrix --generations 3 --patience 2 --seed 42"
```

### TriviaQA 规则冲突诊断和训练题保护检查，p=0.75（2026-11-27，北京时间）

CPU 于 10:51:11 启动完整第二阶段，运行提交为 `13800b60409bb79332448bcef4a43c1ea1fadfcc`。本次双成功供体规则需与 X 作对照：已具备的规则换供体；有冲突时指出同题上的两条相反指令，保留其中一条，只替换导致错误选择的一句。每个提案接受额外 train 检查：4 道相关题和 8 道父本实答正确的保护题，初次回退题由父子各自独立再答一次，确认退步则换供体。满 5 个不同新 skill 后逐个挑战其 dev 父本。初始最高 178/200，最多 3 代，连续两代无替换则早停；随后自动测试最终 best（固定 1,000 题）。

| 项目 | CPU 记录 |
|---|---|
| 第一阶段来源 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075` |
| 实际输出 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261127_105113_evo2_rho075` |
| tmux | socket `trivia-evo2-20261126_170926`，会话 `rule-guard-rho075-20261127_105111` |

CPU 仓库根目录复现命令（使用同一 TokenHub 服务环境，模型和 131072 输出上限继承自来源归档）：

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
source075=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
sock=trivia-evo2-20261126_170926
session="rule-guard-rho075-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
tmux -L "$sock" new-session -d -s "$session" -c "$PWD" \
  "umask 077; tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m scripts.evolution_test.pipeline --source '$source075' --strategy matrix --generations 3 --patience 2 --seed 42"
```

每个供体尝试的 `proposal.json` 记录规则诊断；`train_check/result.json` 记录初筛和复答均退步的题。每代摘要和总 `summary.json` 分开记录 generation、train_check、validation 三项 token 成本。自动 test 的得分及用量另存 `test/summary.json`。

### TriviaQA 英文 EvoPrompt DE v1 最小改动模板，p=0.75（2026-11-27，北京时间）

CPU 于 17:37:26 在独立 tmux 启动完整第二阶段，代码提交为 `17ab073e9382192f22832f776c7317ef740f4982`。[英文模板](skillopt_evolution/prompts/stage2_de_v1_en.txt) 的 SHA-256 为 `2937d20272a7c68478b52b8afc02eaec7d8d3873f69c5c5b8a450a0d45350a4c`。优化模型收到填好材料的模板，返回完整子代或请求换组；生成请求和原始回复均归档。答题模型继续使用 SkillOpt 原始英文模板。每个完成的代须评估 5 个不同的新 skill，使用原有训练题保护检查；最多 3 代、连续 2 代无人替换则停。正常结束后自动评测最终 best 的 1,000 道固定 test。

| 项目 | 本次记录 |
|---|---|
| 第一阶段来源 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075` |
| CPU 实际输出目录 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261127_173741_evo2_rho075` |
| tmux | socket `trivia-evo2-20261126_170926`，会话 `v1-minimal-en-rho075-20261127_173726` |

在 CPU 仓库根目录、同一模型环境下复现：

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
source075=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
sock=trivia-evo2-20261126_170926
session="v1-minimal-en-rho075-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
tmux -L "$sock" new-session -d -s "$session" -c "$PWD" \
  "umask 077; tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m scripts.evolution_test.pipeline --source '$source075' --strategy matrix --generations 3 --patience 2 --seed 42"
```

### TriviaQA 英文 v1 原句替换与答案复制检查，p=0.75（2026-11-27，北京时间）

19:50:40 在 CPU 启动完整二次进化，运行提交 `b7b3896c15f5a2505079b9b0cd29da62b90b8383`。英文 v1 保留四步，父本中的可编辑句与只读内容在生成请求中明确标记。生成器返回一对原句和新句或请求更换供体，程序组装完整子代并检查新句是否加入了本次展示的答案。每个完成的代实际生成并验证 5 个不同子代；最多 3 代，连续两个完成的代无人替换则结束。pipeline 在进化正常完成后自动评测 1,000 道 test。

| 项目 | CPU 实际路径或标识 |
|---|---|
| 第一阶段来源 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075` |
| 本次第二阶段 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261127_195042_evo2_rho075` |
| tmux | socket `trivia-evo2-20261126_170926`，会话 `v1-sentence-rho075-20261127_195040` |

在 CPU 仓库根目录用同一模型环境复现：

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
src=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
sock=trivia-evo2-20261126_170926
session="v1-sentence-rho075-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
tmux -L "$sock" new-session -d -s "$session" -c "$PWD" \
  "umask 077; tmux set-window-option remain-on-exit on && exec .venv/bin/python -B -u -m scripts.evolution_test.pipeline --source '$src' --strategy matrix --generations 3 --patience 2 --seed 42"
```

根目录 `manifest.json` 记录生成模板哈希和来源；`summary.json` 分开统计生成、train 检查和 dev 验证成本。每次换组的原因和命中答案可在相应 `donor_attempts/NN/proposal.json` 核对。最终 test 指标和 test 单独用量见 `test/summary.json`。

### TriviaQA v62 的五条独立编辑，完整 dev（2026-11-28，北京时间）

22:57:31 在 CPU 启动，运行提交 `0cdbeff`。五个子代分别从第一阶段 p=0.75 的 v62 插入一条归档编辑，独立回答 200 道 dev 题。使用归档模型 `deepseek-v4.1-flash-1017/huoshan_L/sfc`、原始答题模板、24 并发和 131072 输出上限。基准为第 62 步的原始答卷 178/200。

| 插入 v62 的编辑 | Dev EM | 修好 | 改坏 |
|---|---:|---:|---:|
| v74 第 3 条 | 172/200 | 0 | 6 |
| v53 第 2 条 | 173/200 | 0 | 5 |
| v35 第 1 条的第一个项目符号 | 173/200 | 0 | 5 |
| v22 第 2 条中分号后的 broad-category 分句 | 178/200 | 3 | 3 |
| v12 第 3 条 | 173/200 | 1 | 6 |

CPU 结果目录为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261128_225731_v62_single_edits_dev`。每个子目录含实际评估的 `skill.md` 和逐题 `evaluation.json`。总用量为 4,505,075 个输入 token 和 97,777 个输出 token。tmux socket 为 `trivia-evo2-20261126_170926`，会话为 `v62-single-edits-20261128_225731`。

在已配置同一模型凭据的 CPU 会话中复现：

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
src=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017L_20261120_001733_agg_b4_rho075
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
out="outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_${stamp}_v62_single_edits_dev"
.venv/bin/python -B -u -m skillopt_evolution.triviaqa_v62_edits --source "$src" --out "$out"
```

### TriviaQA v62 与 v22 单条编辑的配对 test（2026-11-29，北京时间）

00:06:43 在 CPU 启动，运行提交 `b62ef80`。两份 dev 均为 178/200 的冻结文本分别重新回答固定的 1,000 道 test 题。两组均成功作答 1,000 次。实际发送的每份用户提示均与原始 test 归档一致，两组系统提示仅 skill 文本有差别。沿用 dev 分析的五组题面规则，另按原始 v0 答卷划分初始对错。

| 分组 | 题数 | v62 正确 | v22 编辑正确 | 仅 v62 对 | 仅 v22 编辑对 |
|---|---:|---:|---:|---:|---:|
| 全体 | 1000 | 893 | 890 | 12 | 9 |
| 明确问类型、种类、共同类别 | 25 | 21 | 22 | 0 | 1 |
| Where 或明确问城市、国家等位置 | 136 | 129 | 128 | 2 | 1 |
| Who / Whom / Whose 开头 | 116 | 108 | 108 | 0 | 0 |
| 明确问数量、日期等 | 35 | 27 | 27 | 0 | 0 |
| 其余问法 | 688 | 608 | 605 | 10 | 7 |
| 初始 v0 答错 | 171 | 73 | 71 | 8 | 6 |
| 初始 v0 答对 | 829 | 820 | 819 | 4 | 3 |

v62 的整体 EM 为 89.3%，v22 编辑为 89.0%。五种问法等权宏平均 EM 分别为 87.49% 和 88.06%。CPU 结果目录为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261129_000643_v62_v22_paired_test`，两份逐题答卷分别在 `v62/results.jsonl` 和 `v22_edit2/results.jsonl`。根目录的 `summary.json` 包含各组的正确数和仅一方答对的题号。tmux socket 为 `trivia-evo2-20261126_170926`，会话为 `v62-v22-test-20261129_000643`。

在已配置相同凭据的 CPU 仓库中复现：

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
dev=outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261128_225731_v62_single_edits_dev
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
out="outputs/skillopt_triviaqa_deepseek-v4.1-flash-1017-huoshan_L-sfc_${stamp}_v62_v22_paired_test"
.venv/bin/python -B -u -m scripts.evolution_test.triviaqa_v62_pair --dev-run "$dev" --out "$out"
```

## SearchQA 运行目录备份清单（GraphSkillEvo、SkillCome，2026-12-01）

两种方法均使用 CPU 上的固定数据 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`（400 train / 200 dev / 1,400 test）。表中命令在 `/mnt/sdd3/xuancheng/code/github/<方法名>` 下执行，复用各自的 uv 环境。运行提交用于定位当时的代码版本。八个输出目录及各自的 `config.json` 均已于 2026-12-01 在 CPU 上核实。

| 方法 | 配置 | 运行提交 | 仓库内启动命令 | tmux 会话 | CPU 运行目录（绝对路径） |
|---|---|---|---|---|---|
| GraphSkillEvo | 原版完整训练 | `b6bc1fc` | `PYTHONUNBUFFERED=1 bash scripts/run_searchqa_full.sh` | `searchqa-full-graphskillevo-20261201_094441` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_094441` |
| GraphSkillEvo | 仅 dev 温和早停（难题优先，每批 4 题） | `5559654` | `PYTHONUNBUFFERED=1 bash scripts/run_searchqa_full.sh mild` | `searchqa-graph-mild-20261201_121929` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_121929_mild` |
| GraphSkillEvo | dev 温和早停＋训练早停（p=0.75） | `5559654` | `PYTHONUNBUFFERED=1 bash scripts/run_searchqa_full.sh rho075` | `searchqa-graph-rho075-20261201_121929` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_121929_rho075` |
| GraphSkillEvo | dev 温和早停＋训练早停（p=0.5） | `5559654` | `PYTHONUNBUFFERED=1 bash scripts/run_searchqa_full.sh rho050` | `searchqa-graph-rho050-20261201_121929` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_121929_rho050` |
| SkillCome | 原版完整训练 | `baa1464` | `PYTHONUNBUFFERED=1 bash examples/train_searchqa_fixed.sh` | `searchqa-full-skillcome-20261201_094843` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_094843` |
| SkillCome | 仅 dev 温和早停（难题优先，每批 4 题） | `9600f4a` | `PYTHONUNBUFFERED=1 bash examples/train_searchqa_fixed.sh mild` | `searchqa-skillcome-mild-20261201_163027` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_163027_mild` |
| SkillCome | dev 温和早停＋训练早停（p=0.75） | `9600f4a` | `PYTHONUNBUFFERED=1 bash examples/train_searchqa_fixed.sh rho075` | `searchqa-skillcome-rho075-20261201_163027` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_163027_rho075` |
| SkillCome | dev 温和早停＋训练早停（p=0.5） | `9600f4a` | `PYTHONUNBUFFERED=1 bash examples/train_searchqa_fixed.sh rho050` | `searchqa-skillcome-rho050-20261201_163027` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_163027_rho050` |

**SkillCome 三组早停的启动命令。** 本次于北京时间 2026-12-01 16:30:27 用 `ssh cpu` 启动，同一 tmux socket `trivia-evo2-20261126_170926` 下每组一个独立会话，三组并行运行。以下命令在 CPU shell 中执行，时间戳随新运行生成。启动用的 tmux 服务环境需已导出下列六个变量；凭据由运行者提供。

```bash
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
# OPENAI_COMPATIBLE_API_KEY 通过已有环境提供

cd /mnt/sdd3/xuancheng/code/github/SkillCome
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
# 本次使用已配置的 socket；从当前已导出六个变量的 shell 复现时，使用新 socket 继承环境。
sock="searchqa-skillcome-$stamp"
for mode in mild rho075 rho050; do
  name="searchqa-skillcome-$mode-$stamp"
  tmux -L "$sock" new-session -d -s "$name" -c "$PWD" \
    "tmux set-window-option -t $name:0 remain-on-exit on && export PYTHONUNBUFFERED=1 && exec bash examples/train_searchqa_fixed.sh $mode"
done
```

每组均为 24 个答题 worker，候选 dev 每批 4 题。SkillCome 计划 40 步，两个激进组均用 `delta=0.5`、最低 10 步、连续 3 步无明显进展；p=0.75 / 0.5 最早分别在第 30 / 20 步停止。若触发，完成最终慢更新后，用实际保存的最佳 skill 评 test。

**备份时按表中绝对路径复制整个运行目录。** 下列文件名均相对于对应行的运行目录，最终汇总随相应阶段结束写入。

| 要查的数据 | GraphSkillEvo | SkillCome |
|---|---|---|
| 生效配置、训练轨迹 | `config.json`、`history.json`、`generations/` | `config.json`、`history.json`、`steps/`；初始 dev 答卷为 `selection_eval_baseline/results.jsonl` |
| 训练＋dev token | `summary.json` 的 `tokens._total` | `phase_token_usage.json` 的 `train_dev`（含最终慢更新）；`summary.json` 为全流程汇总 |
| 初始 skill 的 test | `test_eval_baseline/eval_summary.json`、`test_eval_baseline/results.jsonl` | `test_eval_baseline/summary.json`、`test_eval_baseline/results.jsonl` |
| 最佳 skill 的 test | `test_eval/eval_summary.json`（`hard` 为 EM，`soft` 为 F1）、`test_eval/results.jsonl` | `test_eval/summary.json`、`test_eval/results.jsonl`；根目录 `summary.json` 的 `test_hard` / `test_soft` 为 EM / F1 |

## GRASP 原版 SearchQA 全量运行（2026-12-01）

本次于北京时间 2026-12-01 17:54:31 在 CPU 启动，GRASP 提交为 `95144a615461eaf316c3173c7b71af8ae2a61c41`。使用 GRASP 原版训练和候选筛选，完整运行 5 个 epoch，未开启难题重排序或两层早停。数据来自 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`，train / dev / test 分别为 400 / 200 / 1,400 题。运行目录和 `config.json` 已在 CPU 核实。

| 项目 | 本次实际值 |
|---|---|
| CPU 运行目录（备份整个目录） | `/mnt/sdd3/xuancheng/searchqa-original-runs/grasp_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_175431_421246_original` |
| tmux socket | `trivia-evo2-20261126_170926` |
| 独立会话与窗口 | `searchqa-grasp-full-20261201_175431:searchqa` |
| 模型与答题并发 | `deepseek-v4.1-flash-1017/huoshan_L/sfc`，24 workers，答题与优化器各自请求 `max_tokens=131072` |

在 Mac 执行 `ssh cpu`，然后在 CPU shell 中执行以下启动命令。此次使用的 tmux 服务环境已配置 `OPENAI_COMPATIBLE_API_KEY`。若在新机器上复现，先在已导出该变量的 shell 中启动新的 tmux socket。每次运行自动生成新的会话名与结果目录。

```bash
set -eu
sock=trivia-evo2-20261126_170926
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
session="searchqa-grasp-full-$stamp"
tmux -L "$sock" new-session -d -s "$session" -n searchqa \
  -c /mnt/sdd3/xuancheng/code/github/GRASP \
  'set -eu
   umask 077
   : "${OPENAI_COMPATIBLE_API_KEY:?An API key must be exported in the tmux environment}"
   export OPENAI_COMPATIBLE_BASE_URL="https://tokenhub.sensetime.com/v1"
   export OPENAI_COMPATIBLE_MODEL="deepseek-v4.1-flash-1017/huoshan_L/sfc"
   export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
   export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
   export SKILLOPT_WORKERS=24
   exec /mnt/sdd3/xuancheng/code/github/SkillOpt/.venv/bin/python -Bu -m benchmarks.searchqa.run'
tmux -L "$sock" set-option -w -t "$session:searchqa" remain-on-exit on
tmux -L "$sock" list-panes -t "$session:searchqa" -F '#{session_name} #{window_name} pid=#{pane_pid} dead=#{pane_dead}'
```

运行顺序是初始 skill 库 test、完整训练与 dev 选优、恢复最佳 skill 库后的 test。逐请求用量见 `api_usage.jsonl`。两个 test 阶段各自结束后，`test_before/summary.json` 与 `test_after/summary.json` 记录 EM、F1 和失败数，逐题回答在各目录的 `predictions.jsonl`。全流程结束后，训练＋dev 成本取 `phase_token_usage.json` 中的 `train_dev.total_tokens`，最佳 epoch 和最终成绩取根目录的 `summary.json`。

## SkillEvoReg 原版 SearchQA 全量运行（2026-12-01）

北京时间 2026-12-01 19:51:50 在 CPU 上启动。固定数据目录为 `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`（400 train / 200 dev / 1,400 test）。训练使用 SkillEvoReg 自带的引擎和正则化流程，计划 8 个 epoch × 10 步。有效候选和当前 skill 各评完整 dev 两遍。此组未开启难题重排序或早停。

| 项目 | 本次实际值 |
|---|---|
| CPU 运行与备份目录 | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_195150_513805_original` |
| tmux socket 和独立会话名 | `searchqa-skillevoreg-full-20261201_195150` |
| 窗口 | `searchqa` |
| SkillEvoReg 仓库与提交 | `/mnt/sdd3/xuancheng/code/github/SkillEvoReg`，`52c038a3dd281fe7087a2425e07abe620353d9cb` |
| 运行环境与模型 | 仓内 `.venv`，Python 3.12.13；DeepSeek 答题、优化与 CCV 走 Chat Completions，向量服务使用 SiliconFlow `BAAI/bge-m3` |
| 答题并发与输出上限 | 24 workers；答题、优化器各自请求 `max_tokens=131072` |

在 Mac 执行 `ssh cpu` 后，在 CPU shell 中导出 `OPENAI_COMPATIBLE_API_KEY` 和 `EMBEDDING_API_KEY`，再执行以下命令。tmux 新 socket 继承当前环境；时间戳使每次复现使用独立会话和新的结果目录。

```bash
set -eu
umask 077
: "${OPENAI_COMPATIBLE_API_KEY:?Export the DeepSeek gateway key}"
: "${EMBEDDING_API_KEY:?Export the SiliconFlow key}"
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
export EMBEDDING_BASE_URL='https://api.siliconflow.cn/v1/embeddings'
export EMBEDDING_MODEL='BAAI/bge-m3'

repo=/mnt/sdd3/xuancheng/code/github/SkillEvoReg
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
session="searchqa-skillevoreg-full-$stamp"
tmux -L "$session" new-session -d -s "$session" -n searchqa -c "$repo" \
  'umask 077 && exec .venv/bin/python -Bu scripts/run_searchqa_fixed.py --full'
tmux -L "$session" set-option -w -t "$session:searchqa" remain-on-exit on
tmux -L "$session" list-panes -t "$session:searchqa" -F '#{session_name} #{window_name} pid=#{pane_pid} dead=#{pane_dead}'
```

备份时复制表内整个目录。启动后即可查 `manifest.json`（提交、模型和数据指纹）、`effective_config.yaml`、`train_dev_llm.jsonl` 和 `train_dev_embedding.jsonl`。训练结束后，`delivery.json` 记录 dev 得分最高的 epoch 末 checkpoint（同分取较早者）及其 SHA-256；随后仅对其运行一次 1,400 题 test。最终 EM、F1、失败数为根目录 `summary.json` 的 `test.em`、`test.f1`、`test.failed`，逐题结果在 `test/results.jsonl`。成本分账在 `phase_token_usage.json`，训练＋dev 的 LLM 和 embedding 用量分别取 `train_dev.llm.total_tokens`、`train_dev.embedding.total_tokens`，最终 test 的 LLM 用量取 `test.llm.total_tokens`。

## SkillEvoReg SearchQA 对照：原版与温和＋激进早停 p=0.5（2026-12-01）

北京时间 20:49:27 在 CPU 单独启动了 `rho050`，与 19:51:50 启动的原版并行。此次正式对照只有这两组。两者均从初始 skill 开始，使用相同的 400/200/1,400 划分、DeepSeek 模型、BGE-M3 和 24 个答题 worker；两种 LLM 角色的输出上限都是 131072。早停组只使用本次运行自己的 dev 历史，每 4 道题检查一次候选（每题两遍）。训练预算 80 步，`p=0.5` 从第 40 步起允许停训，还需满足连续 3 步累计进展为零的条件。

| 正式运行 | CPU 源码目录（启动时提交） | tmux socket 与会话同名，窗口均为 `searchqa` | 已核实的 CPU 结果目录（备份整个目录） |
|---|---|---|---|
| 原版 `--full` | `/mnt/sdd3/xuancheng/code/github/SkillEvoReg`（`52c038a3dd281fe7087a2425e07abe620353d9cb`） | `searchqa-skillevoreg-full-20261201_195150` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_195150_513805_original` |
| 温和＋激进 `p=0.5` | `/mnt/sdd3/xuancheng/code/github/SkillEvoReg-earlystop`（`623a2df7e00fcace533203af8cc9d851cde27511`） | `searchqa-skillevoreg-rho050-20261201_204927` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_204927_303995_rho050` |

### 本次 p=0.5 的启动命令

在 Mac 执行 `ssh cpu`，在 CPU shell 导出 `OPENAI_COMPATIBLE_API_KEY` 和 `EMBEDDING_API_KEY` 后执行下面的命令。本次复用了原版同一组凭证，新的 tmux socket 从启动环境继承它们。模型名、运行时间戳和模式由入口写入新结果目录名。

```bash
set -eu
umask 077
: "${OPENAI_COMPATIBLE_API_KEY:?Export the DeepSeek gateway key}"
: "${EMBEDDING_API_KEY:?Export the SiliconFlow key}"
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
export EMBEDDING_BASE_URL='https://api.siliconflow.cn/v1/embeddings'
export EMBEDDING_MODEL='BAAI/bge-m3'

repo=/mnt/sdd3/xuancheng/code/github/SkillEvoReg-earlystop
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
session="searchqa-skillevoreg-rho050-$stamp"
tmux -L "$session" new-session -d -s "$session" -n searchqa -c "$repo" \
  'umask 077 && exec .venv/bin/python -Bu scripts/run_searchqa_fixed.py --full --early-stop rho050'
tmux -L "$session" set-option -w -t "$session:searchqa" remain-on-exit on
tmux -L "$session" list-panes -t "$session:searchqa" -F '#{session_name} #{window_name} pid=#{pane_pid} dead=#{pane_dead}'
```

`manifest.json` 和 `effective_config.yaml` 可核实提交、数据和开关。根目录 `summary.json` 的 `steps`、`train_early_stop.stopped`、`screening_summary.omitted_candidate_requests` 分别给出实跑步数、是否触发训练早停、第一层少做的候选题次。最终选中的版本见 `delivery.json`。训练结束后仅测一次 1,400 道 test，逐题结果见 `test/results.jsonl`，EM/F1 见 `summary.json` 的 `test.em`、`test.f1`。训练＋dev 的 LLM 成本与 embedding 成本分别取 `phase_token_usage.json` 的 `train_dev.llm.total_tokens`、`train_dev.embedding.total_tokens`，最终 test 的 LLM 成本取 `test.llm.total_tokens`。

### 两个代码目录的关系，以及以后如何统一

**2026-12-02 更新：下述统一已完成。** CPU 上后续实验使用 `SkillEvoReg` 主目录；临时目录名仅用于追溯历史运行。两组新实验的命令与实际路径见本文末尾“SkillEvoReg 主目录统一与 SearchQA 两组早停运行”。

两个检出的 Git remote 都是 `git@github.com:koenshen/SkillEvoReg.git`。`623a2df` 是 `52c038a` 的直接后继。原版已在旧提交上启动，训练结束后还会从其工作目录启动最终 test 子进程，因此这次保留原目录的旧提交，通过 Git 将同一仓库检出到 `SkillEvoReg-earlystop` 运行新配置。新版单个检出已支持用开关选择四种模式。只传 `--full` 时，两版正常从头训练的 80 步配置、双遍完整 dev、候选接受规则、epoch 选优和单次最终 test 相同。精确复查历史实验请使用上表对应的提交；新版的 checkpoint 写入和断点恢复有工程改动。

计划在**两组最终 test 均已完成**、备份目录与两份根 `summary.json` 均已核实后统一。届时在 `/mnt/sdd3/xuancheng/code/github/SkillEvoReg` 用 `git pull --ff-only` 更新，并用 `git merge-base --is-ancestor 623a2df HEAD` 确认当前提交包含早停功能。确认临时检出没有活动作业或独有文件后，再清理 `SkillEvoReg-earlystop`。表内两个实验结果均位于代码目录之外，备份仍按表内的绝对路径办理。

若在统一前从临时检出复现原版，将上一节原版 tmux 命令中的仓库赋值换成 `repo=/mnt/sdd3/xuancheng/code/github/SkillEvoReg-earlystop`，运行参数仍为单独的 `--full`。

统一后，以前的**原版命令继续使用**；上面 p=0.5 的 tmux 命令只需把仓库赋值换成 `repo=/mnt/sdd3/xuancheng/code/github/SkillEvoReg`，tmux 的 `-c "$repo"` 就会使用原目录及其自己的 `.venv`。同一目录下，两条完整实验入口分别为：

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillEvoReg
# 原版
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --full
# 温和＋激进 p=0.5
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --full --early-stop rho050
```

## SearchQA 完整实验对照（统计日期：2026-12-02，北京时间）

固定使用 400 道 train、200 道 dev、1,400 道 test。下表收录 8 个方法、15 种配置。前 5 行是普通对照方法的原版；随后分别比较 SkillOpt、SkillCome 和 SkillEvoReg 与各自早停配置的结果。

三项精度依次为 **EM / F1 / SubEM**，单位为 %。同一配置有多次完整运行时，**粗体为算术均值**，括号列出按时间排序的各次实测值。训练前后提升和早停节省率均先按同一批次配对计算，再取平均，最后四舍五入。步数和 epoch 写作“实际完成 / 原计划”。

| 方法 | 配置 | 实际训练步数或轮数 | 完成的 epoch | 训练＋dev 的 LLM tokens | 较同方法原版节省的 tokens · 节省率 | 训练前 test（EM / F1 / SubEM） | 后测异常题数 | 训练后 test（EM / F1 / SubEM） | 较训练前提升（百分点） |
|---|---|---|---|---:|---|---|---:|---|---|
| SkillGen | 原版 | 三次均 **1/8 轮** | — | **2,515,374**<br>（2,518,901 / 2,503,545 / 2,523,676） | — | **66.93 / 81.00 / 92.83**<br>（65.36 / 80.13 / 92.64；<br>67.93 / 81.35 / 92.93；<br>67.50 / 81.52 / 92.93） | **0.33**（1 / 0 / 0） | **79.64 / 88.10 / 91.93**<br>（78.86 / 87.65 / 91.64；<br>80.21 / 87.92 / 91.43；<br>79.86 / 88.74 / 92.71） | **+12.71 / +7.10 / −0.90**<br>（+13.50 / +7.52 / −1.00；<br>+12.29 / +6.56 / −1.50；<br>+12.36 / +7.23 / −0.21） |
| SkillOpt-Lite | 原版 | 三次均 **3/3 轮** | — | **2,470,046**<br>（2,148,941 / 2,987,216 / 2,273,981） | — | — | **0.67**（1 / 1 / 0） | **81.14 / 88.88 / 92.40**<br>（80.79 / 88.63 / 92.07；<br>81.71 / 88.79 / 92.14；<br>80.93 / 89.22 / 93.00） | — |
| SkillLens | 原版 | 三次均 **1 次 skill 提炼** | — | **2,381,121**<br>（2,472,492 / 2,335,085 / 2,335,787） | — | — | —（0 / 0 / 0） | **80.10 / 88.69 / 92.71**<br>（79.86 / 88.42 / 92.71；<br>79.71 / 88.79 / 93.00；<br>80.71 / 88.87 / 92.43） | — |
| EvoSkill | 原版 | 三次均 **7/7 次迭代** | — | **6,630,964**<br>（7,010,456 / 6,220,302 / 6,662,135） | — | — | **3.00**（9 / 0 / 0） | **79.62 / 87.98 / 91.83**<br>（82.14 / 89.55 / 92.57；<br>75.93 / 85.79 / 91.14；<br>80.79 / 88.61 / 91.79） | — |
| GraphSkillEvo | 原版 | **5/5 代** | — | 16,454,250 | — | 76.00 / 86.87 / 93.43 | 2 | 80.29 / 88.83 / 92.14 | +4.29 / +1.97 / −1.29 |
| **SkillOpt** | **原版** | 两次均 **40/40 步** | 两次均 **4/4** | **60,038,808.5**<br>（51,820,245 / 68,257,372） | — | **75.04 / 86.10 / 93.11**<br>（74.79 / 85.79 / 93.00；<br>75.29 / 86.41 / 93.21） | **0.50**（1 / 0） | **85.21 / 91.80 / 94.36**<br>（84.86 / 91.71 / 94.50；<br>85.57 / 91.88 / 94.21） | **+10.18 / +5.69 / +1.25**<br>（+10.07 / +5.92 / +1.50；<br>+10.29 / +5.47 / +1.00） |
| SkillOpt | 温和 | 两次均 **40/40 步** | 两次均 **4/4** | **24,389,142.5**<br>（20,110,515 / 28,667,770） | **35,649,666 · 59.60%**<br>（31,709,730 · 61.19%；<br>39,589,602 · 58.00%） | **74.61 / 85.90 / 93.00**<br>（75.00 / 85.98 / 92.71；<br>74.21 / 85.83 / 93.29） | **1.00**（2 / 0） | **84.43 / 91.26 / 94.14**<br>（83.07 / 90.51 / 93.71；<br>85.79 / 92.01 / 94.57） | **+9.82 / +5.36 / +1.14**<br>（+8.07 / +4.54 / +1.00；<br>+11.57 / +6.18 / +1.29） |
| SkillOpt | 温和＋激进 `p=0.75` | 两次均 **30/40 步** | 两次均 **3/4** | **19,006,063**<br>（17,248,190 / 20,763,936） | **41,032,745.5 · 68.15%**<br>（34,572,055 · 66.72%；<br>47,493,436 · 69.58%） | **74.25 / 85.71 / 92.75**<br>（74.21 / 85.79 / 93.21；<br>74.29 / 85.64 / 92.29） | **0.50**（1 / 0） | **84.39 / 91.25 / 94.11**<br>（84.64 / 91.54 / 94.14；<br>84.14 / 90.97 / 94.07） | **+10.14 / +5.54 / +1.36**<br>（+10.43 / +5.75 / +0.93；<br>+9.86 / +5.33 / +1.79） |
| SkillOpt | 温和＋激进 `p=0.5` | 两次均 **20/40 步** | 两次均 **2/4** | **13,097,023**<br>（11,981,522 / 14,212,524） | **46,941,785.5 · 78.03%**<br>（39,838,723 · 76.88%；<br>54,044,848 · 79.18%） | **75.21 / 86.21 / 93.25**<br>（75.21 / 86.07 / 92.64；<br>75.21 / 86.34 / 93.86） | **1.00**（1 / 1） | **83.89 / 90.91 / 93.96**<br>（84.29 / 91.13 / 94.14；<br>83.50 / 90.69 / 93.79） | **+8.68 / +4.70 / +0.71**<br>（+9.07 / +5.05 / +1.50；<br>+8.29 / +4.35 / −0.07） |
| **SkillCome** | **原版** | **40/40 步** | **4/4** | 38,079,507 | — | 75.14 / 86.10 / 92.71 | 1 | 84.14 / 90.83 / 93.71 | +9.00 / +4.72 / +1.00 |
| SkillCome | 温和 | **40/40 步** | **4/4** | 23,632,113 | **14,447,394 · 37.94%** | 75.64 / 86.57 / 93.71 | 1 | 83.71 / 90.66 / 93.71 | +8.07 / +4.08 / 0.00 |
| SkillCome | 温和＋激进 `p=0.75` | **30/40 步** | **3/4** | 15,702,440 | **22,377,067 · 58.76%** | 74.36 / 85.86 / 92.71 | 1 | 83.79 / 90.60 / 93.57 | +9.43 / +4.73 / +0.86 |
| SkillCome | 温和＋激进 `p=0.5` | **22/40 步** | **2.2/4**<br>第 3 个 epoch 完成 2/10 步 | 10,061,376 | **28,018,131 · 73.58%** | 75.14 / 86.34 / 93.07 | 2 | 84.57 / 90.83 / 93.36 | +9.43 / +4.49 / +0.29 |
| **SkillEvoReg** | **原版** | **80/80 步** | **8/8** | 662,979,049 | — | — | 1 | 85.14 / 91.54 / 94.07 | — |
| SkillEvoReg | 温和＋激进 `p=0.5` | **41/80 步** | **4.1/8**<br>第 5 个 epoch 完成 1/10 步 | 192,630,192 | **470,348,857 · 70.94%** | — | — | 83.93 / 91.07 / 93.93 | — |

### 统计口径

- **步数与 epoch。** 前五个方法没有原生训练 epoch。SkillGen 三次均在首轮达到原生停止条件；SkillOpt-Lite 从第 1 轮开始计训练，GraphSkillEvo 从第 1 代开始计进化，两者的第 0 轮或代均为初始化。SkillLens 每次先在 400 道训练题上收集轨迹，再执行一次 skill 提炼。后三种方法在 SearchQA 上均为每个 epoch 10 个训练步；温和早停按每批 4 道 dev 题检查候选，训练轮数照常执行。激进配置从 `p` 对应的预算位置起允许停训，实际停止位置取自训练日志。SkillCome 第 22 步后的收尾慢更新计入 token 成本，训练步数仍为 22。
- **成本。** 使用各方法归档的训练＋dev LLM token 计数，包含输入与输出，排除 test 推理和 embedding。SkillOpt 沿用本 README 的逐步口径，累加 `history.json` 各训练步及步内 dev，排除独立的初始和收尾评测。节省量等于同方法、同批次的原版成本减去早停成本，节省率等于节省量除以该批次的原版成本。四个三次重复的普通方法首次答题并发为 24，后两次为 12。
- **精度。** EM 是归一化后的完全匹配率，F1 是与参考答案的词级 F1，SubEM 是归一化后预测与参考答案中任一方包含另一方的比例。SkillGen、SkillLens 和 EvoSkill 的 SubEM 用已保存的逐题预测与固定参考答案补算；同样的计算与 SkillOpt-Lite 三次运行的原生逐题 SubEM 完全一致。原生 SubEM 允许空串匹配，SkillCome 温和组有 1 道空答的 EM 和 F1 为 0、SubEM 为 1。所有精度都保留 1,400 道 test 题作为分母。训练前一栏的“—”表示该方法没有独立前测，因此也没有对应的训练前后提升。SkillOpt 训练后采用 dev 选出的最佳 skill 的 test 成绩。
- **后测异常。** 按题号去重，计最终请求失败、超时、空答、明确拒答和日志可确认的截断。重试成功答完的题不计。异常栏的“—”表示没有观察到这类异常。SkillEvoReg 原版有 1 题被网关内容过滤，原版和 `p=0.5` 均记录到 0 次长度截断；其余方法没有完整保存网关结束原因，无法据此排除所有截断。

## SkillEvoReg 主目录统一与 SearchQA 两组早停运行（2026-12-02）

北京时间 2026-12-02 19:21:26，从 CPU 主目录 `/mnt/sdd3/xuancheng/code/github/SkillEvoReg` 启动两个独立 tmux，并行从头训练。两组的 `manifest.json` 均记录提交 `623a2df7e00fcace533203af8cc9d851cde27511`，与已完成的 `p=0.5` 组一致。以下绝对路径来自实际创建的目录。

| 配置 | 独立 tmux 的 socket / 会话名（窗口均为 `searchqa`） | CPU 结果目录（备份整个目录） |
|---|---|---|
| 纯温和早停 `mild` | `searchqa-skillevoreg-mild-20261202_192126` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261202_192126_760703_mild` |
| 温和＋激进早停 `p=0.75`（`rho075`） | `searchqa-skillevoreg-rho075-20261202_192126` | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261202_192126_760918_rho075` |

**运行状态（北京时间 2026-12-02 22:23）**：两组均按用户要求手动停止，后续会重新启动。温和组已完成 10/80 步，在第 11 步中断；`p=0.75` 已完成 11/80 步，在第 12 步中断。两个目录均保留已有训练和 dev 记录，本次均未进入最终 test。

两组均使用固定的 400 / 200 / 1,400 题，每组独立使用 24 个答题 worker。每批评估 4 个不同的 dev 题号，每题两遍。纯温和组计划跑满 80 步（8 个 epoch）；`rho075` 从第 60 步起允许在连续 3 步累计进展为零时停训。已将两份 `effective_config.yaml` 与 `p=0.5` 的实际配置逐项比对，差异为输出目录和训练早停开关或阈值。启动核验时两组均已产生成功的训练或 dev 请求。训练结束后，程序按 dev 选出 skill，自动评测一次固定的 1,400 道 test。训练＋dev 的 LLM token 见 `phase_token_usage.json` 的 `train_dev.llm.total_tokens`，test 的 EM、F1 见 `summary.json` 的 `test.em`、`test.f1`。

**复现命令**（在 Mac 执行 `ssh cpu`，然后在 CPU 的 Bash 中执行）。新运行会生成新的时间戳和结果目录。可以预先导出两项 API 凭证；本次启动时也可从原 `p=0.5` 的 tmux 中继承。如果旧 socket 已清理，应在启动前从自己的凭据环境导出 `OPENAI_COMPATIBLE_API_KEY` 和 `EMBEDDING_API_KEY`。

```bash
set -euo pipefail
repo=/mnt/sdd3/xuancheng/code/github/SkillEvoReg
expected=623a2df7e00fcace533203af8cc9d851cde27511
test "$(git -C "$repo" rev-parse HEAD)" = "$expected"
# 已导出凭据时直接使用；这次从已完成的 p=0.5 会话继承。
source_socket=searchqa-skillevoreg-rho050-20261201_204927
for key in OPENAI_COMPATIBLE_API_KEY EMBEDDING_API_KEY; do
  if [[ -z ${!key:-} ]]; then
    entry=$(tmux -L "$source_socket" show-environment -g "$key")
    [[ $entry == "$key="?* ]]
    export "$entry"
    unset entry
  fi
done
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
export EMBEDDING_BASE_URL='https://api.siliconflow.cn/v1/embeddings'
export EMBEDDING_MODEL='BAAI/bge-m3'
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
for mode in mild rho075; do
  session="searchqa-skillevoreg-$mode-$stamp"
  tmux -L "$session" new-session -d -s "$session" -n searchqa -c "$repo" \
    "umask 077 && exec .venv/bin/python -Bu scripts/run_searchqa_fixed.py --full --early-stop $mode"
  tmux -L "$session" set-option -w -t "$session:searchqa" remain-on-exit on
  tmux -L "$session" list-panes -t "$session:searchqa" -F '#{session_name} #{pane_current_path} dead=#{pane_dead} pid=#{pane_pid}'
done
```

**已有结果与目录清理。** CPU 主目录已通过 Git 快进到 `623a2df`，随后删除了临时检出 `SkillEvoReg-earlystop`。原版与 `p=0.5` 的结果仍在 2026-12-01 的“SkillEvoReg SearchQA 对照”表所列的外部绝对路径。两组的根 `summary.json` 和 `test/results.jsonl` 在清理前后的 SHA-256 一致。重跑 `p=0.5` 可在当前主目录使用 `--full --early-stop rho050`；追溯第一次原版正式运行仍以当时的提交 `52c038a` 为准。

## TriviaQA、HotpotQA、BIRD：SkillEvoReg 与 SkillCome 原版及 p=0.5（批次 `20261203_001849`）

北京时间 2026-12-03 00:18:49 在 CPU 启动。每个 benchmark 各有两个方法、每个方法各跑原版和温和＋激进 `p=0.5`。12 组分别从头训练，使用独立 tmux，并行执行，每组答题并发 24。SkillEvoReg 使用提交 `c64ae9ad7476c7bcb9b1e93d00cb491cd9a001ef`，SkillCome 使用提交 `506184f9aa7bfaa35c1efca526100ad1f58a73b5`。表内 12 个绝对路径均已在 CPU 核实，启动时各组均有成功的请求或答卷记录。

**停机记录（北京时间 2026-12-03 00:42）。** 为控制 token 费用，手动停止本批全部 6 组 SkillEvoReg。六组都在训练阶段停止，最终 test 均未开始；已生成的日志和训练结果保留在下表原目录。完整步数以 `train/history.json` 为准，停机时正在执行的步骤单列。同期 6 组 SkillCome 继续运行。

| Benchmark | 方法 | 配置 | tmux socket / 会话名 | CPU 结果目录（备份整个目录） | 00:42 停机核对 |
|---|---|---|---|---|---|
| TriviaQA | SkillEvoReg | 原版 | `triviaqa-skillevoreg-full-20261203_001849` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_365980_original` | **手动停止**。已完整保存 5 步，第 6 步执行中停止 |
| TriviaQA | SkillEvoReg | 温和＋激进 `p=0.5` | `triviaqa-skillevoreg-rho050-20261203_001849` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_348137_rho050` | **手动停止**。已完整保存 2 步，第 3 步执行中停止 |
| TriviaQA | SkillCome | 原版 | `triviaqa-skillcome-full-20261203_001849` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849` | 运行中 |
| TriviaQA | SkillCome | 温和＋激进 `p=0.5` | `triviaqa-skillcome-rho050-20261203_001849` | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_rho050` | 运行中 |
| HotpotQA | SkillEvoReg | 原版 | `hotpotqa-skillevoreg-full-20261203_001849` | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_373561_original` | **手动停止**。已完整保存 2 步，第 3 步执行中停止 |
| HotpotQA | SkillEvoReg | 温和＋激进 `p=0.5` | `hotpotqa-skillevoreg-rho050-20261203_001849` | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_384312_rho050` | **手动停止**。已完整保存 1 步，第 2 步执行中停止 |
| HotpotQA | SkillCome | 原版 | `hotpotqa-skillcome-full-20261203_001849` | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849` | 运行中 |
| HotpotQA | SkillCome | 温和＋激进 `p=0.5` | `hotpotqa-skillcome-rho050-20261203_001849` | `/mnt/sdd3/xuancheng/hotpotqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_rho050` | 运行中 |
| BIRD | SkillEvoReg | 原版 | `bird-skillevoreg-full-20261203_001849` | `/mnt/sdd3/xuancheng/bird-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_384293_original` | **手动停止**。已完整保存 1 步，第 2 步执行中停止 |
| BIRD | SkillEvoReg | 温和＋激进 `p=0.5` | `bird-skillevoreg-rho050-20261203_001849` | `/mnt/sdd3/xuancheng/bird-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_395509_rho050` | **手动停止**。已完整保存 0 步，第 1 步执行中停止 |
| BIRD | SkillCome | 原版 | `bird-skillcome-full-20261203_001849` | `/mnt/sdd3/xuancheng/bird-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849` | 运行中 |
| BIRD | SkillCome | 温和＋激进 `p=0.5` | `bird-skillcome-rho050-20261203_001849` | `/mnt/sdd3/xuancheng/bird-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_001849_rho050` | 运行中 |

**复现启动命令。** 从 Mac 执行 `ssh cpu`，在 CPU 的 Bash 中导出有效的 `OPENAI_COMPATIBLE_API_KEY` 和 `EMBEDDING_API_KEY` 后，执行下列命令。本批次在启动环境中继承了先前 SearchQA 使用的两项凭据。每次执行均用当时的北京时间命名新会话，各方法的入口创建带模型名和时间戳的结果目录。每个窗口名为对应的小写 benchmark 名。

```bash
set -euo pipefail
umask 077
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
export EMBEDDING_BASE_URL='https://api.siliconflow.cn/v1/embeddings'
export EMBEDDING_MODEL='BAAI/bge-m3'
: "${OPENAI_COMPATIBLE_API_KEY:?export the LLM API key}"
: "${EMBEDDING_API_KEY:?export the embedding API key}"
export BIRD_DB_ROOT=/mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/data_dev/dev_databases
unset SKILLCOME_SPLIT_DIR SKILLCOME_RUNS_ROOT
repos=/mnt/sdd3/xuancheng/code/github
test "$(git -C "$repos/SkillEvoReg" rev-parse HEAD)" = c64ae9ad7476c7bcb9b1e93d00cb491cd9a001ef
test "$(git -C "$repos/SkillCome" rev-parse HEAD)" = 506184f9aa7bfaa35c1efca526100ad1f58a73b5
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
for bench in triviaqa hotpotqa bird; do
  for method in SkillEvoReg SkillCome; do
    repo="$repos/$method"
    for mode in full rho050; do
      session="$bench-${method,,}-$mode-$stamp"
      if [[ $method == SkillCome ]]; then
        cmd=(bash examples/train_fixed.sh "$bench" "$mode")
      else
        cmd=(.venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark "$bench" --full)
        if [[ $bench == bird ]]; then
          cmd=(.venv/bin/python -Bu scripts/run_bird_fixed.py --full)
        fi
        if [[ $mode == rho050 ]]; then cmd+=(--early-stop rho050); fi
      fi
      printf -v quoted '%q ' "${cmd[@]}"
      tmux -L "$session" new-session -d -s "$session" -n "$bench" -c "$repo" \
        "umask 077 && exec $quoted"
      tmux -L "$session" set-option -w -t "$session:$bench" remain-on-exit on
      tmux -L "$session" display-message -p -t "$session:$bench" '#{session_name} pid=#{pane_pid} dead=#{pane_dead}'
    done
  done
done
```

**结果口径。** TriviaQA 和 HotpotQA 各使用固定的 1,600 / 200 / 1,000 道 train / dev / test，记录 EM 和 F1；BIRD 使用 834 / 200 / 500 道，记录 EX。SkillEvoReg 在训练结束后冻结 dev 选出的 skill，自动评测一次完整 test，结果在 `summary.json` 和 `test/results.jsonl`。SkillCome 在训练结束后分别评测初始和最佳 skill，逐题结果在 `test_eval_baseline/results.jsonl` 和 `test_eval/results.jsonl`。两种方法均在 `phase_token_usage.json` 中将训练＋dev 与 test 用量分开记录。

## SearchQA：SkillOpt × Qwen3.8-27B 单组完整训练（2026-12-03）

北京时间 2026-12-03 14:46:33 在 CPU 启动，SkillOpt 提交为 `7f0d553caa28eb0381528b8b90956445ca8cfa13`。答题和反思并发均为 24，两层早停均关闭，计划 4 个 epoch、40 步。使用公网 Qwen 端点的默认 thinking 模板。固定 train / dev / test 为 400 / 200 / 1,400 题。

| 项目 | 本次运行的实际值 |
|---|---|
| CPU 结果目录（备份整个目录） | `/mnt/sdd3/xuancheng/searchqa-original-runs/skillopt_searchqa_Qwen3.8-27B_20261203_144633_w24_fullval` |
| tmux socket / 会话名 | `qwen27b-searchqa-skillopt-full-w24-20261203_144633`（窗口 `searchqa`） |
| CPU 数据目录 | `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split` |

**复现命令。** 从 Mac 执行 `ssh cpu`，在 CPU 的 Bash 中运行下列命令。重新运行时生成新的时间戳；`mkdir` 成功创建新结果目录后才开始训练。

```bash
set -euo pipefail
umask 077
repo=/mnt/sdd3/xuancheng/code/github/SkillOpt
for k in ${!OPENAI_COMPATIBLE_@} ${!OPTIMIZER_OPENAI_COMPATIBLE_@} ${!TARGET_OPENAI_COMPATIBLE_@}; do
  unset "$k"
done
export OPENAI_COMPATIBLE_BASE_URL='http://106.75.235.194:6077/v1'
export OPENAI_COMPATIBLE_API_KEY='empty'
export OPENAI_COMPATIBLE_MODEL='Qwen3.8-27B'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072 TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}106.75.235.194" no_proxy="${no_proxy:+$no_proxy,}106.75.235.194"

stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
session="qwen27b-searchqa-skillopt-full-w24-$stamp"
out="$HOME/searchqa-original-runs/skillopt_searchqa_${OPENAI_COMPATIBLE_MODEL}_${stamp}_w24_fullval"
args=("$repo/.venv/bin/python" -Bu scripts/train.py --config configs/searchqa/default.yaml --cfg-options
      "env.workers=$SKILLOPT_WORKERS" "gradient.analyst_workers=$SKILLOPT_WORKERS"
      "env.max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"
      model.backend=openai_compatible model.optimizer_backend=openai_compatible model.target_backend=openai_compatible
      "model.optimizer=$OPENAI_COMPATIBLE_MODEL" "model.target=$OPENAI_COMPATIBLE_MODEL"
      evaluation.selection_early_stop=false evaluation.train_early_stop=false "env.out_root=$out")
printf -v argv '%q ' "${args[@]}"
tmux -L "$session" -f /dev/null new-session -d -s "$session" -n searchqa -c "$repo" \
  "umask 077; tmux set-option -w remain-on-exit on && mkdir -- $(printf '%q' "$out") && exec $argv"
```

在结果目录中，`config.json` 保存生效参数，`history.json` 保存训练轨迹和逐步 token 消耗。训练结束后，dev 选出的最佳 skill 的逐题 test 答卷在 `test_eval/results.jsonl`，最后一步 skill 的逐题答卷在 `test_eval_final/results.jsonl`，汇总见 `summary.json`。

## TriviaQA：SkillEvoReg × DeepSeek 单组温和＋激进早停 p=0.5（2026-12-03）

北京时间 2026-12-03 18:23:46 在 CPU 的独立 tmux 中从头启动。运行入口为 SkillEvoReg 提交 `c64ae9ad7476c7bcb9b1e93d00cb491cd9a001ef` 的 `scripts/run_searchqa_fixed.py --benchmark triviaqa --full --early-stop rho050`。这里的 `--full` 选择正式训练和最终 test，`--early-stop rho050` 开启两层早停。

| 本次运行 | CPU 实际位置 |
|---|---|
| SkillEvoReg 工作目录 | `/mnt/sdd3/xuancheng/code/github/SkillEvoReg` |
| 固定数据目录（train / dev / test 为 1,600 / 200 / 1,000 题） | `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/triviaqa_split` |
| 结果目录（备份整个目录） | `/mnt/sdd3/xuancheng/triviaqa-original-runs/skillevoreg_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261203_182347_173030_rho050` |
| tmux socket 和会话名 | `triviaqa-deepseek-skillevoreg-rho050-20261203_182346`，窗口为 `triviaqa` |

**生效参数。** 答题、优化和训练反例均使用 `deepseek-v4.1-flash-1017/huoshan_L/sfc`，推理强度为 `medium`。答题与反思并发均为 24，两种角色的单次输出上限均为 131072。训练预算为 8 个 epoch × 40 步，共 320 步，每步 40 道训练题。dev 按难题优先，每批 4 个题号、每题两遍。训练早停参数为 `p=0.5`、`min_steps=10`、`k=3`、`delta=0.5`、`lambda=0.6`，从第 160 步起满足连续 3 步无进展条件时可停训。

**复现命令。** 在 Mac 执行 `ssh cpu`。在 CPU 的 Bash 中先导出有效的 `OPENAI_COMPATIBLE_API_KEY` 和 `EMBEDDING_API_KEY`，再运行下列命令。每次启动会创建新的会话和带模型名、时间戳的结果目录。

```bash
set -euo pipefail
umask 077
: "${OPENAI_COMPATIBLE_API_KEY:?export the DeepSeek gateway key}"
: "${EMBEDDING_API_KEY:?export the SiliconFlow key}"
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072 TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export EMBEDDING_BASE_URL='https://api.siliconflow.cn/v1/embeddings' EMBEDDING_MODEL='BAAI/bge-m3'

repo=/mnt/sdd3/xuancheng/code/github/SkillEvoReg
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
session="triviaqa-deepseek-skillevoreg-rho050-$stamp"
tmux -L "$session" -f /dev/null new-session -d -s "$session" -n triviaqa -c "$repo" \
  'umask 077; tmux set-option -w remain-on-exit on && exec .venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark triviaqa --full --early-stop rho050'
```

在结果目录内，`manifest.json` 和 `effective_config.yaml` 记录代码版本、数据和生效配置，`train/history.json` 记录已完成的训练步。训练结束后，`delivery.json` 标识按 dev 选定并冻结的 skill；程序自动评测一次全部 1,000 道 test，逐题答卷在 `test/results.jsonl`，EM/F1 在 `summary.json`。训练＋dev 的 LLM token 读 `phase_token_usage.json` 的 `train_dev.llm.total_tokens`，test 单独读 `test.llm.total_tokens`。

## SearchQA 训练题采样与配对随机对照

正式对照使用固定的 400 道 train、200 道 dev 和 1,400 道 test。每轮按原版计划分 10 批，每批原定 40 题，共 4 轮、40 步。采样发生在常规训练步的模型调用前。

| 组名 | `train.sampling_mode` | 训练取题 | dev 评估 |
|---|---|---|---|
| `full` | `all` | 全部 | 完整 dev |
| `mild` | `all` | 全部 | 温和早停，每批 4 题 |
| `history` | `history` | 历史错题并集＋抽查历史全对题 | 温和早停，每批 4 题 |
| `random` | `random` | 从同一原定批次中均匀抽取与 `history` 组数量相同的题 | 温和早停，每批 4 题 |

`history` 首轮覆盖全部训练题。后续各轮必选本次运行中曾有一次有效错答的题，以及尚无有效作答的题。设原定批次中有 `C` 道历次有效作答均正确的题，从中无放回随机抽取 `ceil(q × C)` 道，默认 `q=0.25`。超时、请求异常和跳过均保留先前的有效记录。历史错题本次答对时，反思模型看到的是正确轨迹，之后遇到该题仍然必选。

`random` 使用独立的 skill、答卷和抽样随机数，只从配对 `history` 输出目录读取每批的抽样数量与批次校验信息。配对的两组使用同一份 split、seed、训练批次、`q` 和模型配置，可依次启动或并行启动。并行时，`train.sampling_wait_seconds` 指定等待当前批次数量的最长秒数，默认 1800。

以下为 CPU 上的 Bash 复现配置。先导出有效的 `OPENAI_COMPATIBLE_API_KEY`。同一次对照共享 `group_dir`，每组在其中使用独立目录。

```bash
cd /mnt/sdd3/xuancheng/code/github/SkillOpt
export OPENAI_COMPATIBLE_BASE_URL=https://api.siliconflow.cn/v1
export OPENAI_COMPATIBLE_MODEL=zai-org/GLM-5.3-Flash
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072 TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
mkdir -p outputs
group_dir=$(mktemp -d "$PWD/outputs/searchqa_GLM-5.3-Flash_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_XXXXXX")

run_arm() {
  local arm="$1" mode=all mild=true
  local -a paired=()
  case "$arm" in
    full) mild=false ;;
    mild) ;;
    history) mode=history ;;
    random) mode=random; paired=("train.sampling_reference=$group_dir/history") ;;
    *) return 2 ;;
  esac
  mkdir "$group_dir/$arm" || return 1
  .venv/bin/python -Bu scripts/train.py --config configs/searchqa/default.yaml --cfg-options \
    model.backend=openai_compatible model.optimizer_backend=openai_compatible model.target_backend=openai_compatible \
    "model.target=$OPENAI_COMPATIBLE_MODEL" "model.optimizer=$OPENAI_COMPATIBLE_MODEL" \
    env.split_dir=data/searchqa_split "env.workers=$SKILLOPT_WORKERS" \
    "env.max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS" \
    "train.sampling_mode=$mode" train.easy_keep_ratio=0.25 "${paired[@]}" \
    "evaluation.selection_early_stop=$mild" evaluation.selection_early_stop_batch=4 \
    evaluation.train_early_stop=false "env.out_root=$group_dir/$arm"
}
```

四组分别使用 `run_arm full`、`run_arm mild`、`run_arm history`、`run_arm random`。在同一 shell 中并行启动配对两组时，先用 `run_arm history &`，再用 `run_arm random &`。两者共用上面生成的目录变量。角色环境变量设置输出上限，实际 `max_tokens` 取该上限与调用方预算中的较小值，标准 patch 反思调用的预算为 16,384。

比较 `history` 和 `random` 时同时报告各步实际作答数、训练＋dev 的输入/输出 token 和最终 test EM/F1。逐步成本取 `history.json` 各步 `tokens`，其中已包含候选 dev 费用，`tokens_selection_eval` 用于查看该部分明细。

每个采样批次在发出请求前保存 `train_sampling_plan.json`，包括题目 ID、选择原因、抽样种子和作答 skill 的指纹。配对随机组读取 `training_counts/` 下的题数记录。两种采样模式在双方均使用 `openai_compatible` 后端时，按步将服务端返回的输入、输出用量记入 `token_usage.jsonl`。恢复后用这些回执汇总本步的各次调用；最终 `summary.json → training_sampling` 提供原定题数、实际入选题数以及步内训练＋dev 成本。

小规模 GLM 验收可运行以下命令。使用与上面相同的环境变量，将 `<new-dir>` 换成一个尚不存在的目录。验收从固定 split 取 6 道训练题和 8 道 dev 题，分别跑 2 步历史采样和 2 步配对随机采样，核对后生成 `acceptance.json`。

```bash
.venv/bin/python -B tests/smoke_searchqa_training_sampling.py --split-dir data/searchqa_split --out-root '<new-dir>'
```
