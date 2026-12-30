"""Network-free regression tests for an explicit rollback into a new run."""
import hashlib
import json
from pathlib import Path

import pytest

from skillopt.engine import resume, trainer
from skillopt.engine.resume import Rollback, step_tokens
from skillopt.model import openai_compatible_backend as backend
from skillopt.model.common import TokenTracker
from tests.test_train_early_stop import N_ITEMS, _FakeAdapter, _run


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


DS = "deepseek-v4.1-flash-1017"
DS_SCNET = "DeepSeek-V4.1-Flash-1017"
DS_EVENT = "DeepSeek-V4.1-Flash-1017-Event"
GLM = "z-ai/glm-5.3-flash"
GLM_SCNET = "GLM-5.3-Flash"
GLM_EVENT = "GLM-5.3-Flash-Event"
GLM_SF = "zai-org/GLM-5.3-Flash"
SCNET = "https://api.scnet.cn/api/llm/v1"
APICZ = "https://apicz.boyuerichdata.com/v1"
SENSETIME = "https://token.sensetime.com/api/v1"
SILICONFLOW = "https://api.siliconflow.cn/v1"


def migration_setup(tmp_path, patch, source, target, channel, endpoint):
    src = tmp_path / "old"
    run(src, patch, target_model=source, optimizer_model=source, workers=2, analyst_workers=2,
        num_epochs=1, train_size=6, selection_budget_multiplier=4)
    # The offline trainer stub uses dummy backend names. Restore the actual config fields.
    path = src / "config.json"
    old = dict(json.loads(path.read_text()), target_backend="openai_compatible",
               optimizer_backend="openai_compatible")
    path.write_text(json.dumps(old))
    enable(patch, src, 2)
    patch.setenv("SKILLOPT_RESUME_CHANNEL", channel)
    for role in ("TARGET", "OPTIMIZER"):
        client = backend._initial_config(role.lower())
        client.base_url, client.deployment, client.api_key = endpoint + "/", target, "test-secret"
        patch.setattr(backend, f"{role}_CONFIG", client)
    return dict(old, target_model=target, optimizer_model=target, out_root=str(tmp_path / "new"))


@pytest.mark.parametrize("source,target,channel,endpoint", [
    (DS, DS_SCNET, "scnet", SCNET),
    (DS_SCNET, DS, "sensetime", SENSETIME),
    (DS_SCNET, DS, "apicz", APICZ),
    (DS, DS_EVENT, "scnet", SCNET),
    (DS_EVENT, DS, "sensetime", SENSETIME),
    (DS_EVENT, DS, "apicz", APICZ),
    (DS, DS, "sensetime", SENSETIME),
    (DS, DS, "apicz", APICZ),
    (GLM, GLM_SCNET, "scnet", SCNET),
    (GLM_SCNET, GLM, "apicz", APICZ),
    (GLM, GLM_EVENT, "scnet", SCNET),
    (GLM_EVENT, GLM, "apicz", APICZ),
    (GLM_SCNET, GLM_EVENT, "scnet", SCNET),
    (GLM_EVENT, GLM_SCNET, "scnet", SCNET),
    (GLM, GLM_SF, "siliconflow", SILICONFLOW),
])
def test_channel_resume(tmp_path, monkeypatch, source, target, channel, endpoint):
    cfg = migration_setup(tmp_path, monkeypatch, source, target, channel, endpoint)
    if channel == "siliconflow":
        cfg.update(workers=24, analyst_workers=24)
    rollback = Rollback.from_env(cfg["out_root"])
    dev = [{"id": f"q{i}"} for i in range(N_ITEMS)]
    history, _, _, info = rollback.prepare(cfg, "", dev)
    assert history == json.loads((rollback.source / "history.json").read_text())[:1]
    assert info["first_redone_step"] == 2 and info["retained_step_tokens"] == step_tokens(history)
    saved = (rollback.target / "resume.json").read_text()
    assert json.loads(saved) == info and "test-secret" not in saved
    audit = info[f"{channel}_migration"]
    assert audit["destination_endpoint"] == endpoint
    assert audit["source"] == dict(target_model=source, optimizer_model=source, workers=2, analyst_workers=2)
    assert audit["destination"] == {key: cfg[key] for key in audit["source"]}


@pytest.mark.parametrize("source,plain,event", [(DS, DS_SCNET, DS_EVENT), (GLM, GLM_SCNET, GLM_EVENT)])
def test_scnet_aliases_only_apply_to_channel_matching(tmp_path, monkeypatch, source, plain, event):
    cfg = migration_setup(tmp_path, monkeypatch, source, plain, "scnet", SCNET)
    out = tmp_path / "new"
    rollback = Rollback.from_env(out)
    with pytest.raises(ValueError, match="optimizer_model"):
        rollback.prepare(dict(cfg, optimizer_model=event), "", [])
    with pytest.raises(ValueError, match="workers"):
        rollback.prepare(dict(cfg, workers=24), "", [])
    for attr, value in (("base_url", APICZ), ("deployment", event)):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="endpoint or deployment for optimizer"):
            patch.setattr(backend.OPTIMIZER_CONFIG, attr, value)
            rollback.prepare(cfg, "", [])
    for invalid in (plain + "-Other", plain + "-event", GLM_SCNET if source == DS else DS_SCNET):
        with pytest.raises(ValueError, match="target_model"):
            rollback.prepare(dict(cfg, target_model=invalid, optimizer_model=invalid), "", [])

    # The two aliases cannot be mixed in a source checkpoint or silently swapped on a normal resume.
    old = dict(cfg, target_model=plain, optimizer_model=event)
    monkeypatch.setattr(resume, "_read", lambda path: old)
    monkeypatch.setenv("SKILLOPT_RESUME_CHANNEL", "apicz")
    with pytest.raises(ValueError, match="optimizer_model"):
        monkeypatch.setattr(backend.TARGET_CONFIG, "base_url", APICZ)
        monkeypatch.setattr(backend.TARGET_CONFIG, "deployment", source)
        Rollback.from_env(out).prepare(dict(cfg, target_model=source, optimizer_model=source), "", [])
    old["optimizer_model"] = plain
    monkeypatch.delenv("SKILLOPT_RESUME_CHANNEL")
    with pytest.raises(ValueError, match="configuration mismatch"):
        Rollback.from_env(out).prepare(dict(cfg, target_model=event, optimizer_model=event), "", [])
    assert not out.exists()


@pytest.mark.parametrize("source,target", [(GLM_SCNET, GLM_EVENT), (GLM_EVENT, GLM_SCNET)])
def test_scnet_glm_switch_is_explicit_and_strict(tmp_path, monkeypatch, source, target):
    cfg = migration_setup(tmp_path, monkeypatch, source, target, "scnet", SCNET)
    out = tmp_path / "new"
    with monkeypatch.context() as patch:
        patch.delenv("SKILLOPT_RESUME_CHANNEL")
        with pytest.raises(ValueError, match="configuration mismatch"):
            Rollback.from_env(out).prepare(cfg, "", [])

    rollback = Rollback.from_env(out)
    with pytest.raises(ValueError, match="unsupported scnet migration for target_model"):
        rollback.prepare(dict(cfg, target_model=source, optimizer_model=source), "", [])
    with pytest.raises(ValueError, match="optimizer_model"):
        rollback.prepare(dict(cfg, optimizer_model=source), "", [])
    with pytest.raises(ValueError, match="workers"):
        rollback.prepare(dict(cfg, workers=24), "", [])
    monkeypatch.setattr(backend.TARGET_CONFIG, "base_url", APICZ)
    with pytest.raises(ValueError, match="endpoint or deployment for target"):
        rollback.prepare(cfg, "", [])
    assert not out.exists()


def test_channel_never_starts_fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLOPT_RESUME_CHANNEL", "scnet")
    with pytest.raises(ValueError, match="SKILLOPT_RESUME_FROM"):
        run(tmp_path / "new", monkeypatch)
    assert not (tmp_path / "new").exists()


def test_strict_channel_resume(tmp_path, monkeypatch):
    cfg = migration_setup(tmp_path, monkeypatch, DS, DS_EVENT, "scnet", SCNET)
    out = tmp_path / "new"

    def reject(reason, **changes):
        with pytest.raises(ValueError, match=reason):
            Rollback.from_env(out).prepare({**cfg, **changes}, "", [])
        assert not out.exists()

    with monkeypatch.context() as patch:
        patch.delenv("SKILLOPT_RESUME_CHANNEL")
        reject("configuration mismatch")
    for channel in ("", "invalid", "scnet,apicz"):
        with monkeypatch.context() as patch:
            patch.setenv("SKILLOPT_RESUME_CHANNEL", channel)
            reject("SKILLOPT_RESUME_CHANNEL")
    with monkeypatch.context() as patch:
        patch.setenv("SKILLOPT_RESUME_CHANNEL", "siliconflow")
        reject("unsupported DeepSeek", target_model=GLM_SF, optimizer_model=GLM_SF)
    reject("target_model", target_model=GLM_EVENT, optimizer_model=GLM_EVENT)
    reject("optimizer_model", optimizer_model=DS)
    for key in ("seed", "selection_budget_multiplier", "selection_early_stop_batch", "workers",
                "analyst_workers", "sql_timeout", "max_completion_tokens"):
        reject(key, **{key: 99})
    for role in ("target", "optimizer"):
        reject("endpoint or deployment", **{f"{role}_backend": "openai_chat"})
        for attr, bad in (("base_url", APICZ), ("deployment", DS)):
            with monkeypatch.context() as patch:
                patch.setattr(backend._config_for(role), attr, bad)
                reject(f"endpoint or deployment for {role}")
    with monkeypatch.context() as patch:
        old = json.loads((tmp_path / "old/config.json").read_text())
        patch.setattr(resume, "_read", lambda path: dict(old, optimizer_model=GLM))
        reject("optimizer_model")
        patch.setattr(resume, "_read", lambda path: dict(old, target_model=DS_EVENT, optimizer_model=DS_EVENT))
        reject("unsupported DeepSeek")


def test_siliconflow_only_relaxes_positive_worker_counts(tmp_path, monkeypatch):
    cfg = migration_setup(tmp_path, monkeypatch, GLM, GLM_SF, "siliconflow", SILICONFLOW)
    rollback = Rollback.from_env(cfg["out_root"])
    for bad in (dict(workers=0), dict(analyst_workers=True), dict(workers=2.5), dict(seed=99)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            rollback.prepare({**cfg, **bad}, "", [])
    assert not rollback.target.exists()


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


@pytest.mark.parametrize("source,target,channel,endpoint", [
    (DS, DS_SCNET, "scnet", SCNET),
    (GLM, GLM_SCNET, "scnet", SCNET),
    (GLM_SCNET, GLM_EVENT, "scnet", SCNET),
    (GLM_EVENT, GLM_SCNET, "scnet", SCNET),
    (DS_EVENT, DS, "apicz", APICZ),
])
def test_migrated_bird_checkpoint_initializes_fixed_sampler(tmp_path, monkeypatch, source, target, channel, endpoint):
    from skillopt.engine.train_sampling import TrainItemSampler

    cfg = migration_setup(tmp_path, monkeypatch, source, target, channel, endpoint)
    cfg.update(env="bird", sampling_mode="fixed_random", fixed_keep_ratio=0.25)
    old = dict(cfg, target_model=source, optimizer_model=source, out_root=str(tmp_path / "old"))
    rollback = Rollback.from_env(cfg["out_root"])
    (rollback.source / "config.json").write_text(json.dumps(old))
    # Use the real sampler to generate the original manifest before replay.
    original = tmp_path / "original_sampler"
    TrainItemSampler(old, original)
    manifest = rollback.source / "training_sampling.json"
    saved = (original / manifest.name).read_bytes()
    dev = [{"id": f"q{i}"} for i in range(N_ITEMS)]
    monkeypatch.setenv("SKILLOPT_RESUME_STEP", "1")
    rollback = Rollback.from_env(cfg["out_root"])
    manifest.write_text(json.dumps(dict(json.loads(saved), optimizer_model="unrelated")))
    with pytest.raises(ValueError, match="sampling manifest model mismatch"):
        rollback.prepare(cfg, "", dev)
    assert not rollback.target.exists()
    manifest.write_bytes(saved)
    history, _, _, _ = rollback.prepare(cfg, "", dev)
    sampler = TrainItemSampler(cfg, rollback.target)
    sampler.restore(history, 0)
    assert manifest.read_bytes() == saved
    assert json.loads((rollback.target / manifest.name).read_text()) == dict(
        json.loads(saved), target_model=target, optimizer_model=target,
    )
    with pytest.raises(ValueError, match="Conflicting training sampling record"):
        TrainItemSampler(dict(cfg, fixed_keep_ratio=0.5), rollback.target)
