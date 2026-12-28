"""Network-free regression tests for an explicit rollback into a new run."""
import hashlib
import json
from pathlib import Path

import pytest

from skillopt.engine import resume, trainer
from skillopt.engine.resume import Rollback, step_tokens
from skillopt.model.common import TokenTracker
from tests.test_train_early_stop import _FakeAdapter, _run


class Probe(_FakeAdapter):
    def __init__(self, monkeypatch):
        super().__init__()
        self.contexts = {}
        self.usage = TokenTracker()
        self.patch = monkeypatch
        monkeypatch.setattr(trainer, "get_token_summary", self.usage.summary)
        monkeypatch.setattr(trainer, "run_slow_update", lambda *a, **kw: {"slow_update_content": "GUIDE"})
        monkeypatch.setattr(trainer, "run_meta_skill", lambda **kw: {"meta_skill_content": "MEMORY"})

    def rollout(self, env, skill, out_dir, **kw):
        self.usage.record("rollout", len(env), 1)
        return super().rollout(env, skill, out_dir, **kw)

    def reflect(self, results, skill, batch_dir, **kw):
        step = int(Path(batch_dir).name.split("_")[-1])
        self.contexts[step] = (skill, kw["random_seed"], kw["step_buffer_context"], kw["meta_skill_context"])
        self.patch.setattr(trainer, "apply_patch_with_report", lambda s, p: (
            s + f"\nRULE {step}", [{"status": "applied"}],
        ))
        if step == 2:
            return []
        return super().reflect(results, skill, batch_dir, **kw)


def run(root, patch, **options):
    return _run(root, patch, adapter=Probe(patch), env="searchqa", skill_init="missing.md",
                lr_scheduler="cosine", selection_early_stop_batch=4, eval_test=True, **options)


def enable(patch, source, step):
    patch.setenv("SKILLOPT_RESUME_FROM", str(source))
    patch.setenv("SKILLOPT_RESUME_STEP", str(step))


@pytest.mark.parametrize("step,esv", [(1, True), (4, False), (5, True), (6, True), (14, True)])
def test_rollback_matches_continuous_run(tmp_path, monkeypatch, step, esv):
    src, dst = tmp_path / "old", tmp_path / "new"
    opts = dict(use_slow_update=True, use_meta_skill=True, selection_early_stop=esv)
    original, expected, probe = run(src, monkeypatch, **opts)
    assert "resume" not in expected
    # Treat the tail as contaminated, including its best skill and latest state.
    (src / "best_skill.md").write_text("wrong")
    (src / "runtime_state.json").write_text("invalid")
    (src / "traces").mkdir()
    (src / "traces/target.jsonl").write_text("old trace")
    before = {f: f.read_bytes() for f in src.rglob("*") if f.is_file()}
    enable(monkeypatch, src, step)
    actual, summary, resumed = run(dst, monkeypatch, **opts)
    assert before == {f: f.read_bytes() for f in src.rglob("*") if f.is_file()}
    assert not (dst / "traces").exists()
    assert resumed.contexts == {i: c for i, c in probe.contexts.items() if i >= step}
    assert actual[:step - 1] == original[:step - 1]
    for a, b in zip(actual, original, strict=True):
        for key in ("action", "best_step", "candidate_hash", "edit_budget", "selection_early_stop", "tokens"):
            assert a.get(key) == b.get(key)
    assert summary["resume"]["scheduler_steps"] == max(0, step - 2)
    assert summary["step_train_dev_tokens"] == step_tokens(original)
    assert summary["test_hard"] == expected["test_hard"]
    assert summary["baseline_selection_hard"] == expected["baseline_selection_hard"]


def test_refuse_unsafe_or_incomplete_restore(tmp_path, monkeypatch):
    src, dst = tmp_path / "old", tmp_path / "new"
    run(src, monkeypatch)
    monkeypatch.setenv("SKILLOPT_RESUME_FROM", str(src))
    with pytest.raises(ValueError, match="SKILLOPT_RESUME_STEP"):
        Rollback.from_env(dst)
    enable(monkeypatch, src, 4)
    for bad in [src, src / "child", tmp_path]:
        with pytest.raises(ValueError, match="separate"):
            Rollback.from_env(bad)
    monkeypatch.setenv("LLM_TRACE_DIR", str(src / "traces"))
    with pytest.raises(ValueError, match="LLM_TRACE_DIR"):
        Rollback.from_env(dst)
    monkeypatch.delenv("LLM_TRACE_DIR")
    with pytest.raises(ValueError, match="seed"):
        run(dst, monkeypatch, seed=42)
    (src / "steps/step_0001/trajectory_digest.json").unlink()
    with pytest.raises(ValueError, match="trajectory_digest"):
        run(dst, monkeypatch)
    assert not (dst / "history.json").exists()
    (dst / "steps").mkdir()
    with pytest.raises(ValueError, match="fresh"):
        Rollback.from_env(dst)


@pytest.fixture
def triviaqa_split(tmp_path, monkeypatch):
    root = tmp_path / "triviaqa_split"
    hashes = {}
    for split in ("train", "val", "test"):
        path = root / split / "items.json"
        path.parent.mkdir(parents=True)
        data = json.dumps([{"id": split}]).encode()
        path.write_bytes(data)
        hashes[split] = hashlib.sha256(data).hexdigest()
    manifest = tmp_path / "split_manifest.json"
    manifest.write_text(json.dumps({"materialized_sha256": hashes}))
    monkeypatch.setattr(resume, "_TRIVIAQA_MANIFEST", manifest)
    return root


def test_resume_relocated_triviaqa(tmp_path, monkeypatch, triviaqa_split):
    src = tmp_path / "old"
    run(src, monkeypatch, split_mode="split_dir", split_dir="/old/data/triviaqa_split")
    enable(monkeypatch, src, 4)
    opts = dict(split_mode="split_dir", split_dir=str(triviaqa_split))
    with pytest.raises(ValueError, match="seed"):
        run(tmp_path / "wrong_seed", monkeypatch, seed=42, **opts)
    _, summary, _ = run(tmp_path / "new", monkeypatch, **opts)
    assert summary["resume"]["retained_steps"] == 3


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_refuse_changed_triviaqa_split(tmp_path, triviaqa_split, split):
    old = dict(env="searchqa", split_mode="split_dir", split_dir="/old/data/triviaqa_split")
    (tmp_path / "config.json").write_text(json.dumps(old))
    (triviaqa_split / split / "items.json").write_text("[]")
    with pytest.raises(ValueError, match="configuration mismatch.*split_dir"):
        Rollback(tmp_path, tmp_path / "out", 4).prepare(dict(old, split_dir=str(triviaqa_split)), "", [])


def test_triviaqa_relocation_scope(triviaqa_split):
    old = dict(env="searchqa", split_mode="split_dir", split_dir="/old/data/triviaqa_split")
    cfg = dict(old, split_dir=str(triviaqa_split))
    assert not resume._verified_triviaqa_relocation(dict(old, split_dir="/old/searchqa_split"), cfg)
    assert not resume._verified_triviaqa_relocation(dict(old, env="bird"), dict(cfg, env="bird"))
    (triviaqa_split / "train/first.json").write_text("[]")
    assert not resume._verified_triviaqa_relocation(old, cfg)


def test_sampled_prefix_uses_late_receipt_once(tmp_path, monkeypatch):
    from skillopt.envs.searchqa.dataloader import SearchQADataLoader

    class Sampled(Probe):
        def get_dataloader(self):
            loader = SearchQADataLoader()
            loader._splits = {"train": [{"id": str(i)} for i in range(10)],
                              "val": [{"id": f"q{i}"} for i in range(20)]}
            return loader

        def build_env_from_batch(self, batch, **kw):
            return batch.payload

        def rollout(self, env, skill, out_dir, **kw):
            rows = super().rollout(env, skill, out_dir, **kw)
            for row in rows:
                row.update(em=row["hard"], agent_ok=True, response="ok")
            return rows

    src, dst = tmp_path / "old", tmp_path / "new"
    opts = dict(env="searchqa", skill_init="missing.md", sampling_mode="fixed_random", fixed_keep_ratio=0.5)
    full, _, _ = _run(src, monkeypatch, adapter=Sampled(monkeypatch), **opts)
    enable(monkeypatch, src, 4)
    actual, summary, _ = _run(dst, monkeypatch, adapter=Sampled(monkeypatch), **opts)
    assert [r["training_sampling"] for r in actual] == [r["training_sampling"] for r in full]
    assert summary["training_sampling"]["step_train_dev_tokens"] == step_tokens(full)

    # Add one response received after the original step snapshot.
    cfg = json.loads((src / "config.json").read_text())
    cfg.update(optimizer_backend="openai_compatible", target_backend="openai_compatible")
    (src / "config.json").write_text(json.dumps(cfg))
    journal = src / "steps/step_0001/token_usage.jsonl"
    receipt = dict(stage="rollout", selection=False, prompt_tokens=1, completion_tokens=1)
    journal.write_text(json.dumps(receipt) + "\n")
    monkeypatch.setenv("SKILLOPT_RESUME_STEP", "2")
    out = tmp_path / "receipts"
    dev = [{"id": f"q{i}"} for i in range(20)]
    with pytest.raises(ValueError, match="truncated receipts"):
        Rollback.from_env(out).prepare(cfg, "", dev)
    with journal.open("a") as stream:
        stream.write(json.dumps(dict(receipt, prompt_tokens=20, selection=True)) + "\n")
        stream.write(json.dumps(dict(receipt, prompt_tokens=5, selection=True)) + "\n")
    history, _, _, info = Rollback.from_env(out).prepare(cfg, "", dev)
    assert info["retained_step_tokens"] == {"prompt_tokens": 26, "completion_tokens": 3}
    assert history[0]["tokens_selection_eval"]["rollout"]["calls"] == 2
    assert not (out / "steps/step_0002").exists()
