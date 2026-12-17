"""Offline checks for optional OpenAI-compatible trace recording."""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletion

from skillopt.model import openai_compatible_backend as api
from skillopt.model import trace_recorder

USAGE = {
    "prompt_tokens": 44, "completion_tokens": 23, "total_tokens": 67,
    "completion_tokens_details": {"reasoning_tokens": 21},
    "prompt_tokens_details": {"cached_tokens": 5}, "prompt_cache_hit_tokens": 5,
}


def completion(content="43", **extra):
    return ChatCompletion(
        id="resp-1", model="served", created=1, object="chat.completion", usage=USAGE,
        choices=[dict(index=0, finish_reason="stop",
                      message=dict(role="assistant", content=content, **extra))],
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake = Mock(api_key="never-save-this")
    fake.chat.completions.create.return_value = completion(reasoning_content="mock\n思考")
    monkeypatch.setattr(api, "_get_client", lambda role: fake)
    monkeypatch.setattr(api, "tracker", api.TokenTracker())
    monkeypatch.setattr(api, "_step_usage", None)
    monkeypatch.setenv("LLM_TRACE_DIR", str(tmp_path / "traces"))
    return fake.chat.completions.create


def test_opt_in_preserves_response_and_step_receipts(client, tmp_path, monkeypatch):
    directory = tmp_path / "traces"
    journal = tmp_path / "token_usage.jsonl"
    api.set_step_usage_path(journal, selection=True)
    monkeypatch.delenv("LLM_TRACE_DIR")
    old = api.chat_target("skill", "题目", stage="rollout")
    assert not directory.exists()
    monkeypatch.setenv("LLM_TRACE_DIR", str(directory))
    assert api.chat_target("skill", "题目", stage="rollout") == old
    assert client.call_args_list[0] == client.call_args_list[1]
    assert journal.read_text().splitlines()[0] == journal.read_text().splitlines()[1]
    assert len(journal.read_text().splitlines()) == 2
    raw = (directory / "target.jsonl").read_text()
    assert "never-save-this" not in raw
    row = json.loads(raw)
    assert (row["method"], row["role"], row["stage"]) == ("SkillOpt", "target", "rollout")
    assert row["request"] == {k: v for k, v in client.call_args.kwargs.items() if k != "timeout"}
    assert row["model"] == "served" and row["response_id"] == "resp-1"
    assert row["response"]["content"] == old[0]
    assert row["response"]["reasoning_content"] == "mock\n思考"
    assert row["usage"] == USAGE
    assert api.get_token_summary()["_total"]["total_tokens"] == 134


def test_retry_and_missing_fields(client, tmp_path, monkeypatch):
    plain = completion()
    plain.usage = None
    client.side_effect = [TimeoutError(), plain]
    monkeypatch.setattr(api.time, "sleep", lambda _: None)
    answer, _ = api.chat_optimizer_messages([{"role": "user", "content": "merge"}],
                                             retries=2, stage="merge", return_message=True)
    assert answer.content == "43" and client.call_count == 2
    row = json.loads((tmp_path / "traces/optimizer.jsonl").read_text())
    assert row["stage"] == "merge" and row["role"] == "optimizer"
    assert row["usage"] is None and row["response"]["reasoning_content"] is None
    assert api.get_token_summary()["_total"]["calls"] == 1


def test_disk_error_does_not_retry_or_change_usage(client, monkeypatch, caplog):
    monkeypatch.setattr(trace_recorder, "_append", Mock(side_effect=OSError("secret-diagnostic")))
    text, usage = api.chat_optimizer("system", "question", retries=3)
    assert text == "43" and usage["completion_tokens"] == 23 and client.call_count == 1
    assert api.get_token_summary()["_total"]["calls"] == 1
    assert "LLM trace write failed" in caplog.text and "secret-diagnostic" not in caplog.text


def test_threaded_append_and_role_separation(client, tmp_path):
    def run(i):
        fn = api.chat_target_messages if i % 2 else api.chat_optimizer_messages
        fn([{"role": "user", "content": str(i) + "\n" + "文" * 5000}], stage="same")

    run(0)
    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(run, range(1, 101)))
    ids = set()
    for parity, role in enumerate(("optimizer", "target")):
        rows = [json.loads(s) for s in (tmp_path / f"traces/{role}.jsonl").read_text().splitlines()]
        assert all(row["role"] == role for row in rows)
        assert sorted(int(row["request"]["messages"][0]["content"].splitlines()[0])
                      for row in rows) == list(range(parity, 101, 2))
        ids.update(row["call_id"] for row in rows)
    assert len(ids) == 101
