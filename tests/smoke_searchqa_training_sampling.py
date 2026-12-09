"""Live SearchQA sampling acceptance: two tiny, independent trainer runs."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ITEMS = 6
DEV_ITEMS = 8
Q = 0.25


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_smoke_split(source, dest):
    for split, count in (("train", TRAIN_ITEMS), ("val", DEV_ITEMS), ("test", 0)):
        items = []
        if count:
            source_items = read_json(source / split / "items.json")
            ids = read_json(ROOT / "data" / "searchqa_id_split" / split / "items.json")
            if [r["id"] for r in source_items] != [r["id"] for r in ids]:
                raise ValueError(f"{split} IDs differ from the fixed SearchQA split")
            items = source_items[:count]
            if any(not r.get("context") or not r.get("answers") for r in items):
                raise ValueError(f"Missing materialized SearchQA fields in {split}")
        folder = dest / split
        folder.mkdir(parents=True)
        (folder / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


def train(mode, root, model, workers, max_tokens):
    output = root / mode
    options = [
        "model.backend=openai_compatible", "model.target_backend=openai_compatible",
        "model.optimizer_backend=openai_compatible", f"model.target={model}",
        f"model.optimizer={model}", f"env.workers={workers}",
        f"env.max_completion_tokens={max_tokens}", f"env.split_dir={root / 'split'}",
        f"env.out_root={output}", "train.num_epochs=2", f"train.train_size={TRAIN_ITEMS}",
        f"train.batch_size={TRAIN_ITEMS}", f"train.sampling_mode={mode}",
        f"train.easy_keep_ratio={Q}", "optimizer.use_slow_update=false",
        "optimizer.use_meta_skill=false", "evaluation.eval_test=false",
        "evaluation.selection_early_stop=true", "evaluation.selection_early_stop_batch=4",
        "evaluation.train_early_stop=false",
    ]
    if mode == "random":
        options.append(f"train.sampling_reference={root / 'history'}")
    cmd = [sys.executable, "-Bu", "scripts/train.py", "--config", "configs/searchqa/default.yaml",
           "--cfg-options", *options]
    print(f"Running {mode} in {output}", flush=True)
    with (root / f"{mode}.log").open("x", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def verify(run, mode, scheduled_ids):
    summary = read_json(run / "summary.json")
    records = read_json(run / "history.json")
    assert summary["total_steps"] == len(records) == 2
    assert read_json(run / "runtime_state.json")["last_completed_step"] == 2
    assert summary["test_hard"] is None and not list(run.glob("test_eval*"))
    cfg = summary["config"]
    assert cfg["sampling_mode"] == mode and cfg["selection_early_stop_batch"] == 4
    assert cfg["selection_early_stop"] and not cfg["train_early_stop"]
    sizes, ordered_batches = [], []
    wrong = set()
    costs = {"prompt_tokens": 0, "completion_tokens": 0}
    dev_counts = []
    for step, record in enumerate(records, 1):
        folder = run / "steps" / f"step_{step:04d}"
        plan = read_json(folder / "train_sampling_plan.json")
        selected = set(plan["selected_ids"])
        assert set(plan["scheduled_ids"]) == scheduled_ids
        assert plan["selected_ids"] == [i for i in plan["scheduled_ids"] if i in selected]
        ordered_batches.append(plan["scheduled_ids"])
        raw = (folder / "rollout" / "results.jsonl").read_text(encoding="utf-8").splitlines()
        answers = [json.loads(line) for line in raw if line.strip()]
        assert len(answers) == len(selected) and {str(r["id"]) for r in answers} == selected
        assert all(r.get("agent_ok") and r.get("phase") not in ("error", "timeout") for r in answers)
        if step == 1:
            assert selected == scheduled_ids
        elif mode == "history":
            assert wrong <= selected
            assert len(selected) == len(wrong) + math.ceil((TRAIN_ITEMS - len(wrong)) * Q)
        wrong.update(str(r["id"]) for r in answers if r["hard"] == 0)
        sizes.append(len(selected))
        gate = record.get("selection_early_stop")
        if gate is not None:
            assert gate["batch_size"] == 4 and gate["n_total"] == DEV_ITEMS
            assert gate["n_evaluated"] in (4, DEV_ITEMS)
        dev_counts.append(gate["n_evaluated"] if gate is not None else None)
        for field in costs:
            used = sum(stage[field] for stage in record["tokens"].values())
            assert used > 0, f"Step {step} has no recorded {field}"
            costs[field] += used
    return ordered_batches, {
        "train_items_per_step": sizes, "ever_wrong_ids_at_end": sorted(wrong),
        "candidate_dev_items_per_step": dev_counts, "step_tokens": costs,
        "run_tokens_including_initial_dev": summary["token_summary"]["_total"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True, help="Fresh directory for both smoke runs")
    args = parser.parse_args()
    model = os.environ["OPENAI_COMPATIBLE_MODEL"]
    workers = int(os.environ["SKILLOPT_WORKERS"])
    max_tokens = int(os.environ["TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"])
    root = args.out_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    make_smoke_split(args.split_dir.resolve(), root / "split")
    ids = {str(r["id"]) for r in read_json(root / "split/train/items.json")}
    report = {}
    batches = {}
    for mode in ("history", "random"):
        train(mode, root, model, workers, max_tokens)
        batches[mode], report[mode] = verify(root / mode, mode, ids)
    assert batches["history"] == batches["random"]
    assert report["history"]["train_items_per_step"] == report["random"]["train_items_per_step"]
    assert report["history"]["train_items_per_step"][1] < TRAIN_ITEMS, "No train items were skipped"
    report.update(model=model, workers=workers, dev_items=DEV_ITEMS, output=str(root))
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (root / "acceptance.json").write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
