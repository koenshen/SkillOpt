"""Run the real 40-step trainer and SearchQA batch planner entirely offline."""

from pathlib import Path

import pytest

from skillopt.engine import trainer
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.model.common import TokenTracker
from tests.test_train_early_stop import _run


class OfflineSearchQA(SearchQAAdapter):
    def __init__(self):
        split = Path(__file__).resolve().parents[1] / "data/searchqa_id_split"
        super().__init__(split_mode="split_dir", split_dir=str(split))
        self.training_batches = []
        self.usage = TokenTracker()

    def rollout(self, env, skill, out_dir, **kwargs):
        ids = [r["id"] for r in env]
        if kwargs.get("use_eval_feedback"):
            self.training_batches.append(ids)
        results = []
        for item_id in ids:
            self.usage.record("rollout", 7, 2)
            score = int(int(item_id[:2], 16) % 4 != 0)
            results.append(dict(id=item_id, em=score, hard=score, soft=float(score),
                                response="mock answer", agent_ok=True))
        return results

    def reflect(self, results, skill, batch_dir, **kwargs):
        self.usage.record("analyst", 13, 5)
        if Path(batch_dir).name == "step_0001":
            return []
        return [{"source_type": "failure", "patch": {"edits": [{"op": "add"}]}}]


def test_interrupted_dev_cannot_supply_answers_for_a_new_candidate(tmp_path, monkeypatch):
    class ResumeProbe(OfflineSearchQA):
        def __init__(self, label, interrupt):
            super().__init__()
            self.label = label
            self.interrupt = interrupt

        def reflect(self, *args, **kwargs):
            monkeypatch.setattr(trainer, "apply_patch_with_report", lambda skill, patch: (
                skill + self.label, [{"status": "applied"}],
            ))
            return super().reflect(*args, **kwargs)

        def rollout(self, env, skill, out_dir, **kwargs):
            cache = Path(out_dir)
            if cache.name == "selection_eval":
                cache.mkdir(exist_ok=True)
                owner = cache / "simulated_cached_answer"
                if owner.exists():
                    assert owner.read_text() == skill
                owner.write_text(skill)
                if self.interrupt:
                    raise RuntimeError("interrupted after caching a dev answer")
            return super().rollout(env, skill, out_dir, **kwargs)

    settings = dict(env="searchqa", train_size=400, batch_size=200, num_epochs=1,
                    selection_early_stop=True, selection_early_stop_batch=4, sel_env_num=8,
                    sampling_mode="history", easy_keep_ratio=0.25)
    with pytest.raises(RuntimeError, match="interrupted after caching"):
        _run(tmp_path, monkeypatch, adapter=ResumeProbe("first attempt", True), **settings)
    rows, summary, _ = _run(tmp_path, monkeypatch, adapter=ResumeProbe("next attempt", False), **settings)
    assert len(rows) == summary["total_steps"] == 2
    step = tmp_path / "steps/step_0002"
    assert (step / "selection_eval/simulated_cached_answer").read_text().endswith("next attempt")
    original, = step.glob("interrupted_dev/*/selection_eval/simulated_cached_answer")
    assert original.read_text().endswith("first attempt")


def test_searchqa_sampling_preserves_schedule_and_charges_skipped_steps(tmp_path, monkeypatch):
    def run(name, mode, q, **settings):
        adapter = OfflineSearchQA()
        monkeypatch.setattr(trainer, "get_token_summary", adapter.usage.summary)
        rows, summary, _ = _run(
            tmp_path / name, monkeypatch, adapter=adapter, env="searchqa", seed=42,
            train_size=400, batch_size=40, num_epochs=4, selection_early_stop=True,
            selection_early_stop_batch=4, train_early_stop=False, sel_env_num=8,
            sampling_mode=mode, easy_keep_ratio=q, **settings,
        )
        assert len(rows) == summary["total_steps"] == len(adapter.training_batches) == 40
        assert [row["epoch"] for row in rows] == [e for e in range(1, 5) for _ in range(10)]
        assert rows[0]["action"] == "skip_no_patches"
        first_count = 20 if mode == "fixed_random" else 40
        assert len(adapter.training_batches[0]) == first_count
        assert rows[0]["tokens"]["rollout"] == {
            "calls": first_count, "prompt_tokens": 7 * first_count, "completion_tokens": 2 * first_count,
        }
        if mode == "fixed_random":
            sampling = summary["training_sampling"]
            assert sampling["fixed_keep_ratio"] == 0.5
            assert (sampling["scheduled"], sampling["selected"]) == (1600, 800)
        assert rows[0]["tokens"]["analyst"] == {"calls": 1, "prompt_tokens": 13, "completion_tokens": 5}
        return adapter.training_batches

    full = run("full", "all", 1)
    assert run("fixed", "fixed_random", 0.25, fixed_keep_ratio=0.5) == [batch[:20] for batch in full]
    assert run("keep-all", "history", 1) == full
    history = run("history", "history", 0.25)
    random = run("random", "random", 0.25, sampling_reference=str(tmp_path / "history"))
    assert full[:10] == history[:10] == random[:10]
    assert all(0 < len(batch) < 40 for batch in history[10:])
    assert list(map(len, random)) == list(map(len, history))
    assert any(a != b for a, b in zip(history[10:], random[10:]))


@pytest.mark.parametrize("mode,size", [("all", 40), ("fixed_random", 10)])
def test_selection_budget_only_scales_selection(tmp_path, monkeypatch, mode, size):
    from skillopt.config import flatten_config, load_config
    from skillopt.optimizer import clip

    config = Path(__file__).resolve().parents[1] / "configs/searchqa/default.yaml"
    original = [4] * 13 + [3] * 13 + [2] * 14
    doubled = [8] * 9 + [7] * 7 + [6] * 7 + [5] * 7 + [4] * 10
    edits = [{"op": "append", "content": str(i)} for i in range(10)]

    class BudgetProbe(OfflineSearchQA):
        reflect = SearchQAAdapter.reflect

        def setup(self, cfg):
            super().setup(cfg)
            # Replace _run's pass-through selector with the real one and a fixed ranking.
            monkeypatch.setattr(trainer, "merge_patches", lambda *a, **kw: {"edits": edits})
            monkeypatch.setattr(trainer, "rank_and_select", clip.rank_and_select)
            monkeypatch.setattr(clip, "chat_optimizer", lambda **kw: (
                '{"selected_indices": [9,8,7,6,5,4,3,2,1,0]}', {},
            ))

    batches = {}
    for multiplier in (None, 1, 2):
        overrides = [] if multiplier is None else [f"optimizer.selection_budget_multiplier={multiplier}"]
        cfg = flatten_config(load_config(str(config), overrides=overrides))
        reflection_budgets = []

        def reflect(**kwargs):
            reflection_budgets.append(kwargs["edit_budget"])
            return [{"source_type": "failure", "patch": {"edits": [{"op": "add"}]}}]

        monkeypatch.setattr("skillopt.gradient.reflect.run_minibatch_reflect", reflect)
        adapter = BudgetProbe()
        adapter.edit_budget = cfg["edit_budget"]
        rows, summary, _ = _run(
            tmp_path / str(multiplier), monkeypatch, adapter=adapter, env="searchqa", seed=42,
            train_size=400, batch_size=40, num_epochs=4, selection_early_stop=True,
            selection_early_stop_batch=4, sel_env_num=8, sampling_mode=mode, fixed_keep_ratio=0.25,
            **{k: cfg[k] for k in ("edit_budget", "min_edit_budget", "lr_scheduler",
                                   "selection_budget_multiplier") if k in cfg},
        )
        assert reflection_budgets == [4] * 40
        expected = doubled if multiplier == 2 else original
        assert [r["edit_budget"] for r in rows] == expected
        assert [r["n_edits_ranked"] for r in rows] == expected
        assert summary["config"]["edit_budget"] == 4
        assert summary["config"]["min_edit_budget"] == 2
        assert summary["config"].get("selection_budget_multiplier") == multiplier
        batches[multiplier] = adapter.training_batches
        assert [len(batch) for batch in adapter.training_batches] == [size] * 40
    assert batches[None] == batches[1] == batches[2]


@pytest.mark.parametrize("options", [
    {"selection_budget_multiplier": value} for value in (0, -1, 1.5, True, "2", None)
] + [
    {"selection_budget_multiplier": 2, "lr_control_mode": "autonomous"},
    {"selection_budget_multiplier": 2, "lr_scheduler": "autonomous"},
])
def test_invalid_selection_budget(tmp_path, monkeypatch, options):
    with pytest.raises(ValueError, match="selection_budget_multiplier"):
        _run(tmp_path, monkeypatch, **options)
    assert not (tmp_path / "config.json").exists()


def test_selection_budget_resume(tmp_path, monkeypatch):
    from tests.test_step_resume import enable, run

    src = tmp_path / "original"
    expected, _, _ = run(src, monkeypatch, selection_budget_multiplier=2)
    with pytest.raises(ValueError, match="selection_budget_multiplier"):
        run(src, monkeypatch)
    enable(monkeypatch, src, 6)
    with pytest.raises(ValueError, match="selection_budget_multiplier"):
        run(tmp_path / "mismatch", monkeypatch)
    actual, _, _ = run(tmp_path / "resumed", monkeypatch, selection_budget_multiplier=2)
    assert [r.get("edit_budget") for r in actual] == [r.get("edit_budget") for r in expected]
