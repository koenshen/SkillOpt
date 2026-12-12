import json
from dataclasses import replace

import pytest

from skillopt.datasets.base import BatchSpec
from skillopt.engine.train_sampling import TrainItemSampler, prepare_candidate_dev_cache


def config(mode="history", **settings):
    return dict(env="searchqa", sampling_mode=mode, seed=42, sampling_wait_seconds=0, **settings)


def test_selection_cache_reuses_only_the_bound_candidate(tmp_path):
    cache = tmp_path / "selection_eval"
    cache.mkdir()
    rows = cache / "results.jsonl"
    rows.write_text('{"id":"old_unmarked"}\n')
    prepare_candidate_dev_cache(tmp_path, "first")
    assert not rows.exists()
    rows.write_text('{"id":"first_partial"}\n')
    prepare_candidate_dev_cache(tmp_path, "first")
    assert "first_partial" in rows.read_text()
    prepare_candidate_dev_cache(tmp_path, "second")
    assert not rows.exists()
    rows.write_text('{"id":"second_partial"}\n')
    prepare_candidate_dev_cache(tmp_path, None)  # the replayed step skips or hits the in-memory cache
    assert not rows.exists()
    archived = (tmp_path / "interrupted_dev").glob("*/selection_eval/results.jsonl")
    assert {json.loads(p.read_text())["id"] for p in archived} == {"old_unmarked", "first_partial", "second_partial"}


def batch(n=40):
    return BatchSpec("train", "train", 7, n, [{"id": str(i), "question": str(i)} for i in range(n)])


def select(sampler, scheduled, epoch, step=None, skill="abc"):
    step = epoch if step is None else step
    return sampler.select(
        scheduled, epoch=epoch, step=step, microbatch=0,
        batch_dir=str(sampler.root / "steps" / f"step_{step:04d}"), skill_hash=skill,
    )


def answers(plan, wrong=(), invalid=()):
    return [
        {"id": i, "agent_ok": i not in invalid, "response": "answer", "em": int(i not in wrong),
         "fail_reason": "EM=0: wrong" if i in wrong else ""}
        for i in reversed(plan["selected_ids"])
    ]


def test_forever_wrong_success_and_api_failures(tmp_path):
    s = TrainItemSampler(config(), tmp_path)
    b = batch(5)
    initial, p = select(s, b, 1)
    assert initial is b
    rows = answers(p, wrong={"0"}, invalid={"1"})
    broken = next(row for row in rows if row["id"] == "2")
    broken.update(em=0, fail_reason="error: failed before scoring")
    assert s.observe(p, rows)["invalid_ids"] == ["1", "2"]
    _, p2 = select(s, b, 2, skill="other")
    assert p2["reasons"]["0"] == "ever_wrong"
    assert p2["reasons"]["1"] == p2["reasons"]["2"] == "unknown"
    sampled = next(i for i, reason in p2["reasons"].items() if reason == "sampled_correct")
    outcome = s.observe(p2, answers(p2, wrong={sampled}))
    assert outcome["new_wrong_ids"] == [sampled]
    assert outcome["correct_ids"] == ["0", "1", "2"]
    _, p3 = select(s, b, 3)
    assert p3["reasons"]["0"] == p3["reasons"][sampled] == "ever_wrong"


def test_fixed_random_uses_the_scheduled_prefix_on_restart(tmp_path):
    settings = config("fixed_random", fixed_keep_ratio=0.14)
    sampler = TrainItemSampler(settings, tmp_path)
    scheduled = batch(50)
    picked, plan = select(sampler, scheduled, epoch=1)
    assert picked.payload == scheduled.payload[:7]
    assert plan["fixed_keep_ratio"] == 0.14
    assert not (tmp_path / "training_counts").exists()
    assert select(TrainItemSampler(settings, tmp_path), scheduled, epoch=1)[1] == plan
    assert select(sampler, batch(9), epoch=2)[0].payload == batch(9).payload[:2]
    with pytest.raises(ValueError, match="Conflicting"):
        TrainItemSampler({**settings, "fixed_keep_ratio": 0.5}, tmp_path)


def test_counts_match_without_revealing_identities(tmp_path):
    b = batch()
    h = TrainItemSampler(config(), tmp_path / "history")
    r = TrainItemSampler(config("random", sampling_reference=str(h.root)), tmp_path / "random")
    with pytest.raises(TimeoutError, match="count"):
        select(r, b, 1)
    for s in (h, r):
        first, p = select(s, b, 1)
        assert first is b
        s.observe(p, answers(p, wrong=set(map(str, range(12)))))
    sub, p = select(h, b, 2)
    rand, pr = select(r, b, 2)
    assert sub.seed == rand.seed == b.seed
    assert len(sub.payload) == len(rand.payload) == 12 + 7
    assert p["selected_ids"] != pr["selected_ids"]
    assert rand.payload == [item for item in b.payload if item["id"] in pr["selected_ids"]]
    public = json.loads((h.root / "training_counts" / "step_0002_batch_00.json").read_text())
    assert public["selected_count"] == 19
    assert not (public.keys() & {"selected_ids", "scheduled_ids", "reasons", "skill_hash", "correct_ids"})
    with pytest.raises(ValueError, match="different settings or scheduled items"):
        bad = TrainItemSampler(config("random", sampling_reference=str(h.root)), tmp_path / "bad")
        select(bad, replace(b, payload=list(reversed(b.payload))), 1)


def test_resume_reuses_plan_and_only_restores_committed_observations(tmp_path):
    s = TrainItemSampler(config(), tmp_path)
    b = batch(8)
    _, p1 = select(s, b, 1)
    obs1 = s.observe(p1, answers(p1, wrong={"1"}))
    _, p2 = select(s, b, 2)
    extra = next(i for i in p2["selected_ids"] if i != "1")
    obs2 = s.observe(p2, answers(p2, wrong={extra}))
    hist = [{"step": 1, "training_sampling": [obs1]}, {"step": 2, "training_sampling": [obs2]}]
    restarted = TrainItemSampler(config(), tmp_path)
    restarted.restore(hist, 1)
    assert restarted.ever_wrong == {"1"}
    assert select(restarted, b, 2)[1] == p2
    restarted.restore(hist, 2)
    assert restarted.ever_wrong == {"1", extra}
    with pytest.raises(ValueError, match="Missing training sampling"):
        restarted.restore([{"step": 1}], 1)
    with pytest.raises(ValueError, match="Conflicting"):
        TrainItemSampler(config(easy_keep_ratio=0.5), tmp_path)
    with pytest.raises(ValueError, match="saved sampling plan"):
        select(restarted, b, 2, skill="different")
    cache = tmp_path / "steps/step_0002/rollout"
    cache.mkdir()
    (cache / "results.jsonl").write_text('{"id":"not-selected"}\n')
    with pytest.raises(ValueError, match="outside this training sample"):
        select(restarted, b, 2)


@pytest.mark.parametrize("ratio,expected", [(0, 0), (1, 8)])
def test_ratio_extremes(tmp_path, ratio, expected):
    s = TrainItemSampler(config(easy_keep_ratio=ratio), tmp_path)
    b = batch(8)
    _, p = select(s, b, 1)
    s.observe(p, answers(p))
    picked, plan = select(s, b, 2)
    assert picked.batch_size == len(plan["selected_ids"]) == expected
    if ratio == 1:
        assert picked is b
    else:
        assert s.observe(plan, [])["union_size"] == 0
    with pytest.raises(ValueError, match="unscheduled"):
        s.observe(plan, [{"id": "stray"}])


def test_incompatible_mode_and_model_pair_fail_with_clear_errors(tmp_path):
    s = TrainItemSampler(config(target_model="one"), tmp_path / "producer")
    select(s, batch(8), 1)
    consumer = TrainItemSampler(config("random", target_model="two", sampling_reference=str(s.root)),
                                tmp_path / "consumer")
    with pytest.raises(ValueError, match="different settings"):
        select(consumer, batch(8), 1)
    with pytest.raises(ValueError, match="sampling_reference"):
        TrainItemSampler(config("random"), tmp_path)
    (tmp_path / "history.json").write_text("[]")
    with pytest.raises(ValueError, match="no sampling manifest"):
        TrainItemSampler(config(), tmp_path)
