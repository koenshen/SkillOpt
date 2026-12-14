"""Offline checks for fixed train sampling and mild dev stopping."""
import json
import sqlite3
from pathlib import Path

import pytest

from skillopt.config import flatten_config, load_config
from skillopt.engine.train_sampling import TrainItemSampler
from skillopt.envs.bird import rollout as bird
from skillopt.envs.bird.dataloader import BirdDataLoader
from skillopt.envs.searchqa.dataloader import SearchQADataLoader


@pytest.mark.parametrize("bench,size,steps", [
    ("searchqa", 400, 10), ("triviaqa", 1600, 40), ("hotpotqa", 1600, 40), ("bird", 834, 21),
])
def test_fixed_schedule_preserves_benchmark_defaults(tmp_path, bench, size, steps):
    base = Path(__file__).resolve().parents[1] / "configs" / bench
    original = flatten_config(load_config(str(base / "default.yaml")))
    cfg = flatten_config(load_config(str(base / "fixed_random.yaml")))
    assert original["sampling_mode"] == "all" and not original["selection_early_stop"]
    assert cfg == {**original, "sampling_mode": "fixed_random", "fixed_keep_ratio": 0.5,
                   "selection_early_stop": True, "selection_early_stop_batch": 4}
    assert cfg["use_gate"] and not cfg["train_early_stop"] and cfg["eval_test"]
    assert (cfg["train_size"], cfg["num_epochs"], cfg["batch_size"], cfg["accumulation"]) == (size, 4, 40, 1)

    # Small stand-ins for the split files, using the real per-benchmark loaders.
    fields = {"db_id": "db", "prompt": "q", "SQL": "SELECT 1"} if bench == "bird" else {}
    for split, count in (("train", size), ("val", 1), ("test", 1)):
        (tmp_path / split).mkdir()
        rows = [{"id": f"{split}-{i}", **fields} for i in range(count)]
        (tmp_path / split / "items.json").write_text(json.dumps(rows))
    loader_cls = BirdDataLoader if bench == "bird" else SearchQADataLoader
    loader = loader_cls(split_mode="split_dir", split_dir=str(tmp_path))
    loader.setup(cfg)
    sampler = TrainItemSampler(cfg, tmp_path / "out")
    for epoch in range(1, 5):
        batches = loader.plan_train_epoch(epoch=epoch, steps_per_epoch=steps, accumulation=1,
                                          batch_size=cfg["batch_size"], seed=cfg["seed"])
        selected = []
        for index, batch in enumerate(batches, 1):
            step = (epoch - 1) * steps + index
            kept, plan = sampler.select(batch, epoch=epoch, step=step, microbatch=0,
                                        batch_dir=str(sampler.root / str(step)), skill_hash="fixed")
            count = 17 if bench == "bird" and index == steps else 20
            assert kept.batch_size == count and kept.payload == batch.payload[:count]
            selected.extend(plan["selected_ids"])
        assert len(selected) == len(set(selected)) == size // 2


def test_bird_observes_execution_accuracy_and_distinguishes_failures(tmp_path, monkeypatch):
    (tmp_path / "db").mkdir()
    with sqlite3.connect(tmp_path / "db/db.sqlite") as db:
        db.execute("CREATE TABLE t (x INTEGER)")
        db.execute("INSERT INTO t VALUES (1)")

    def answer(user, **kwargs):
        if user == "timeout":
            raise TimeoutError("no response")
        return user, {}

    monkeypatch.setattr(bird, "chat_target", answer)
    replies = ["SELECT x FROM t", "SELECT 2", "SELECT missing FROM t", "timeout", ""]
    items = [{"id": str(i), "prompt": sql, "db_id": "db", "SQL": "SELECT 1"}
             for i, sql in enumerate(replies)]
    results = [bird.process_one(item, str(tmp_path), "", str(tmp_path)) for item in items]
    sampler = TrainItemSampler({"env": "bird", "sampling_mode": "fixed_random"}, tmp_path)
    plan = {"selected_ids": [item["id"] for item in items], "scheduled_count": 10,
            "microbatch": 0, "skill_hash": "fixed"}
    obs = sampler.observe(plan, results)
    assert obs["correct_ids"] == ["0"]
    assert obs["wrong_ids"] == ["1", "2"]
    assert obs["invalid_ids"] == ["3", "4"]


@pytest.mark.parametrize("env,mode", [("bird", "history"), ("bird", "random"), ("other", "fixed_random")])
def test_unsupported_sampling_stays_disabled(tmp_path, env, mode):
    with pytest.raises(ValueError, match="Unsupported training sampling"):
        TrainItemSampler({"env": env, "sampling_mode": mode}, tmp_path)
