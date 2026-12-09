"""Tests for the generic OpenAI-compatible model backend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import skillopt.model as model
from skillopt.model import backend_config
from skillopt.model import openai_compatible_backend as backend


class _CompletionRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        message = SimpleNamespace(content="ok", tool_calls=[])
        usage = SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class _Client:
    def __init__(self, recorder: _CompletionRecorder) -> None:
        self.chat = SimpleNamespace(completions=recorder)


@pytest.fixture(autouse=True)
def isolate_backend_state(monkeypatch: pytest.MonkeyPatch):
    optimizer_backend = backend_config.get_optimizer_backend()
    target_backend = backend_config.get_target_backend()
    optimizer_config = vars(backend.OPTIMIZER_CONFIG).copy()
    target_config = vars(backend.TARGET_CONFIG).copy()
    backend.reset_token_tracker()
    yield
    backend.set_step_usage_path(None)
    backend.reset_token_tracker()
    vars(backend.OPTIMIZER_CONFIG).update(optimizer_config)
    vars(backend.TARGET_CONFIG).update(target_config)
    backend_config.set_optimizer_backend(optimizer_backend)
    backend_config.set_target_backend(target_backend)
    backend._reset_clients()


def test_step_usage_follows_request_and_survives_resume(tmp_path, monkeypatch):
    previous = tmp_path / "step01.jsonl"
    following = tmp_path / "step02.jsonl"

    class LateResponse(_CompletionRecorder):
        def create(self, **kwargs):
            backend.set_step_usage_path(following)
            return super().create(**kwargs)

    monkeypatch.setattr(backend, "_get_client", lambda role: _Client(LateResponse()))
    backend.set_step_usage_path(previous, selection=True)
    backend.chat_target("system", "user", stage="rollout", retries=1)
    assert backend.read_step_usage(following) == {}
    single = {"rollout": {"calls": 1, "prompt_tokens": 2, "completion_tokens": 3}}
    assert backend.read_step_usage(previous, selection_only=True) == single

    backend.set_step_usage_path(None)
    backend.set_step_usage_path(previous)
    backend.chat_target("system", "user", stage="rollout", retries=1)
    assert backend.read_step_usage(previous, selection_only=True) == single
    assert backend.read_step_usage(previous) == {
        "rollout": {"calls": 2, "prompt_tokens": 4, "completion_tokens": 6}
    }


def test_step_usage_write_failure_does_not_resend_request(tmp_path, monkeypatch):
    recorder = _CompletionRecorder()
    monkeypatch.setattr(backend, "_get_client", lambda role: _Client(recorder))
    backend.set_step_usage_path(tmp_path / "step.jsonl")

    def disk_full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(backend, "_append_step_usage", disk_full)
    with pytest.raises(OSError, match="disk full"):
        backend.chat_target("system", "user", retries=3)
    assert len(recorder.calls) == 1


def test_configure_preserves_role_specific_values() -> None:
    model.configure_openai_compatible(
        base_url="https://shared.example/v1",
        api_key="shared-key",
        model="shared-model",
        optimizer_base_url="https://optimizer.example/v1",
        optimizer_api_key="optimizer-key",
        optimizer_model="optimizer-model",
        target_base_url="https://target.example/v1",
        target_api_key="target-key",
        target_model="target-model",
    )

    assert backend.OPTIMIZER_CONFIG.base_url == "https://optimizer.example/v1"
    assert backend.OPTIMIZER_CONFIG.api_key == "optimizer-key"
    assert backend.OPTIMIZER_CONFIG.deployment == "optimizer-model"
    assert backend.TARGET_CONFIG.base_url == "https://target.example/v1"
    assert backend.TARGET_CONFIG.api_key == "target-key"
    assert backend.TARGET_CONFIG.deployment == "target-model"


def test_optimizer_and_target_route_to_their_own_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    optimizer_calls = _CompletionRecorder()
    target_calls = _CompletionRecorder()
    monkeypatch.setattr(
        backend,
        "_get_client",
        lambda role: _Client(optimizer_calls if role == "optimizer" else target_calls),
    )
    model.set_optimizer_backend("openai_compatible")
    model.set_target_backend("openai_compatible")
    backend.OPTIMIZER_CONFIG.deployment = "optimizer-model"
    backend.TARGET_CONFIG.deployment = "target-model"

    model.chat_optimizer("system", "user", retries=1)
    model.chat_target_messages([{"role": "user", "content": "question"}], retries=1)

    assert optimizer_calls.calls[0]["model"] == "optimizer-model"
    assert target_calls.calls[0]["model"] == "target-model"


def test_client_creation_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    builds: list[str] = []

    def build(config: backend.OpenAICompatibleConfig) -> _Client:
        builds.append(config.deployment)
        return _Client(_CompletionRecorder())

    backend._reset_clients()
    monkeypatch.setattr(backend, "_build_client", build)
    assert builds == []

    backend._get_client("optimizer")
    backend._get_client("optimizer")

    assert builds == [backend.OPTIMIZER_CONFIG.deployment]


def test_combined_token_summary_counts_each_backend_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def make(stage: str) -> dict[str, dict[str, int]]:
        return {
            stage: {
                "calls": 1,
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
            },
            "_total": {
                "calls": 1,
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
            },
        }

    monkeypatch.setattr(model._openai, "get_token_summary", lambda: make("azure"))
    monkeypatch.setattr(model._claude, "get_token_summary", lambda: make("claude"))
    monkeypatch.setattr(model._qwen, "get_token_summary", lambda: make("qwen"))
    monkeypatch.setattr(model._minimax, "get_token_summary", lambda: make("minimax"))
    monkeypatch.setattr(model._openai_compat, "get_token_summary", lambda: make("openai_compatible"))

    combined = model.get_token_summary()

    assert set(combined) - {"_total"} == {"azure", "claude", "qwen", "minimax", "openai_compatible"}
    expected_stage_total = {
        "calls": 1,
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }
    for stage in {"azure", "claude", "qwen", "minimax", "openai_compatible"}:
        assert combined[stage] == expected_stage_total
    assert combined["_total"] == {
        "calls": 5,
        "prompt_tokens": 10,
        "completion_tokens": 15,
        "total_tokens": 25,
    }


class _FailingThenOk(_CompletionRecorder):
    """Raises the given errors in order, then succeeds."""

    def __init__(self, errors: list[Exception]) -> None:
        super().__init__()
        self.errors = list(errors)

    def create(self, **kwargs: Any) -> Any:
        if self.errors:
            self.calls.append(kwargs)
            raise self.errors.pop(0)
        return super().create(**kwargs)


_RPM_429 = RuntimeError(
    "Error code: 429 - {'error': {'message': 'RPM (Requests Per Minute) limit of the "
    "model deepseek-v4-1-flash is exceeded. Please try again later', 'type': 'TooManyRequests'}}"
)
_QUOTA_403 = RuntimeError(
    "Error code: 403 - {'error': {'message': 'token quota is not enough, token remain "
    "quota: 0.05', 'code': 'pre_consume_token_quota_failed'}}"
)


def _patch_client(monkeypatch: pytest.MonkeyPatch, recorder: _CompletionRecorder) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(backend, "_get_client", lambda role: _Client(recorder))
    monkeypatch.setattr(backend.time, "sleep", sleeps.append)
    return sleeps


def test_rate_limit_errors_do_not_use_up_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _FailingThenOk([_RPM_429] * 8)
    sleeps = _patch_client(monkeypatch, recorder)

    text, _ = backend.chat_target("system", "user", retries=5)

    assert text == "ok"
    assert len(sleeps) == 8
    assert all(s >= 7.5 for s in sleeps)  # rate-limit back-off, not the 1-2-4s one


def test_rate_limit_wait_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_COMPATIBLE_RATE_LIMIT_MAX_WAIT_SECONDS", "40")
    recorder = _FailingThenOk([_RPM_429] * 100)
    sleeps = _patch_client(monkeypatch, recorder)

    with pytest.raises(RuntimeError, match="failed after 2 retries"):
        backend.chat_target("system", "user", retries=2)

    assert sum(sleeps) <= 40 + 1 + 2  # rate-limit budget plus the two normal back-offs


def test_quota_error_is_not_treated_as_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _FailingThenOk([_QUOTA_403] * 10)
    sleeps = _patch_client(monkeypatch, recorder)

    with pytest.raises(RuntimeError, match="failed after 3 retries"):
        backend.chat_target("system", "user", retries=3)

    assert sleeps == [1, 2, 4]
    assert len(recorder.calls) == 3


def test_is_rate_limited_uses_status_code() -> None:
    err = RuntimeError("busy")
    err.status_code = 429  # type: ignore[attr-defined]
    assert backend._is_rate_limited(err)
    assert not backend._is_rate_limited(_QUOTA_403)
