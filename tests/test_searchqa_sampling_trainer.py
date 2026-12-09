"""Run the real 40-step trainer and SearchQA batch planner entirely offline."""

from pathlib import Path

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
        assert rows[0]["tokens"]["rollout"] == {"calls": 40, "prompt_tokens": 280, "completion_tokens": 80}
        assert rows[0]["tokens"]["analyst"] == {"calls": 1, "prompt_tokens": 13, "completion_tokens": 5}
        return adapter.training_batches

    full = run("full", "all", 1)
    assert run("keep-all", "history", 1) == full
    history = run("history", "history", 0.25)
    random = run("random", "random", 0.25, sampling_reference=str(tmp_path / "history"))
    assert full[:10] == history[:10] == random[:10]
    assert all(0 < len(batch) < 40 for batch in history[10:])
    assert list(map(len, random)) == list(map(len, history))
    assert any(a != b for a, b in zip(history[10:], random[10:]))
