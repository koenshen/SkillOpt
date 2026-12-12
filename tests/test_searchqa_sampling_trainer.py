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
