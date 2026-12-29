"""Tests for the generic OpenAI-compatible model backend."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import Headers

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


_SCNET_LIMIT = "Request Rate Reaches Maximum Limit"


def _scnet_error(message=_SCNET_LIMIT, status=429):
    exc = RuntimeError(f"Error code: {status} - {message} (request_id: test)")
    exc.status_code = status
    return exc


@pytest.fixture
def scnet_waits(monkeypatch):
    waits = []
    event = threading.Event()
    monkeypatch.setattr(event, "wait", waits.append)
    monkeypatch.setattr(backend, "_quota_exhausted", event)
    monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=lambda: sum(waits), sleep=None))
    monkeypatch.setenv("OPENAI_COMPATIBLE_RATE_LIMIT_MAX_WAIT_SECONDS", "40")
    for config in (backend.TARGET_CONFIG, backend.OPTIMIZER_CONFIG):
        config.base_url = "https://api.scnet.cn/api/llm/v1"
    return waits


@pytest.mark.parametrize("chat", [backend.chat_target, backend.chat_optimizer])
def test_scnet_recovers_without_spending_ordinary_retries(monkeypatch, scnet_waits, chat, tmp_path):
    nested = _scnet_error("busy")
    nested.body = {"error": {"message": _SCNET_LIMIT}}
    raw = _scnet_error("busy")
    raw.body = _SCNET_LIMIT
    recorder = _FailingThenOk([nested, raw, _scnet_error(), _scnet_error(), _scnet_error()])
    sleeps = _patch_client(monkeypatch, recorder)
    receipt = tmp_path / "usage.jsonl"
    backend.set_step_usage_path(receipt)
    text, usage = chat("system", "question", stage="test", retries=1)
    assert text == "ok" and usage["total_tokens"] == 5
    assert not sleeps and recorder.calls == [recorder.calls[0]] * 6
    assert len(scnet_waits) == 5 and 15 <= scnet_waits[0] <= 30
    assert scnet_waits[-1] > scnet_waits[0] and all(0 < delay <= 180 for delay in scnet_waits)
    assert backend.get_token_summary()["_total"]["calls"] == 1
    assert backend.read_step_usage(receipt) == {"test": {"calls": 1, "prompt_tokens": 2, "completion_tokens": 3}}


def test_scnet_retry_after_only_pauses_current_item(monkeypatch, scnet_waits):
    err = _scnet_error()
    err.response = SimpleNamespace(headers=Headers({"Retry-After": "300"}))
    sleeps = _patch_client(monkeypatch, _FailingThenOk([err]))
    other = backend.RolloutTimer(180)
    with backend.RolloutTimer(180) as timer:
        backend.chat_target("system", "question", retries=1)
    now = sum(scnet_waits)
    assert now >= 300 and not sleeps
    assert other.expired(now) and not timer.expired(now + 179) and timer.expired(now + 180)


def test_scnet_retry_after_date_and_invalid_headers():
    now = datetime(2026, 12, 30, 1, 0, tzinfo=timezone.utc)
    err = _scnet_error()
    err.response = SimpleNamespace(headers=Headers({"Retry-After": "Wed, 30 Dec 2026 01:05:00 GMT"}))
    assert backend._scnet_delay(err, 0, now) == 300
    for value in ("bad", "inf", "-1", "nan"):
        err.response.headers["Retry-After"] = value
        assert 15 <= backend._scnet_delay(err, 0, now) <= 30


def test_scnet_retry_after_cannot_extend_deadline(monkeypatch, scnet_waits, capsys):
    err = _scnet_error()
    err.response = SimpleNamespace(headers=Headers({"Retry-After": "86400"}))
    recorder = _FailingThenOk([err])
    sleeps = _patch_client(monkeypatch, recorder)
    with pytest.raises(backend.SenseTimeQuotaExhausted):
        backend.chat_optimizer("system", "question", retries=1)
    assert scnet_waits == [21600] and not sleeps and len(recorder.calls) == 1
    assert "SCNET RATE EXHAUSTED" in capsys.readouterr().out


def test_sensetime_quota_keeps_fixed_interval(monkeypatch, scnet_waits, capsys):
    backend.TARGET_CONFIG.base_url = "https://token.sensetime.com/api/v1"
    err = RuntimeError("quota")
    err.status_code = 403
    err.body = {"message": "已达到使用限制或余额不足", "ref_code": 400001}
    sleeps = _patch_client(monkeypatch, _FailingThenOk([err, err]))
    backend.chat_target("system", "question", retries=1)
    assert scnet_waits == [180, 180] and not sleeps
    logs = capsys.readouterr().out
    assert "SENSETIME QUOTA RECOVERED" in logs and "2/120" in logs and "SCNET" not in logs


@pytest.mark.parametrize("host,status,message", [
    ("api.scnet.cn", 429, "Token Plan quota has been exceeded"),
    ("api.scnet.cn.example", 429, _SCNET_LIMIT),
    ("token.sensetime.com", 429, _SCNET_LIMIT),
    ("api.scnet.cn", 401, _SCNET_LIMIT),
    ("api.scnet.cn", 403, _SCNET_LIMIT),
])
def test_other_responses_keep_generic_backoff(monkeypatch, scnet_waits, host, status, message):
    backend.TARGET_CONFIG.base_url = f"https://{host}/v1"
    monkeypatch.setattr(backend, "_rate_limit_sleep", lambda _: 15)
    sleeps = _patch_client(monkeypatch, _FailingThenOk([_scnet_error(message, status)]))
    backend.chat_target("system", "question", retries=2)
    assert scnet_waits == []
    assert sleeps == ([15] if status == 429 else [1])


def test_scnet_exhaustion_does_not_score_bird_item(monkeypatch, scnet_waits, tmp_path):
    from skillopt.envs.bird import rollout

    model.set_target_backend("openai_compatible")
    sleeps = _patch_client(monkeypatch, _FailingThenOk([_scnet_error()] * 2000))
    item = dict(id="1", prompt="question", SQL="SELECT 1")
    with pytest.raises(backend.SenseTimeQuotaExhausted) as stop:
        rollout.run_batch([item], str(tmp_path), "skill", db_root=str(tmp_path), workers=1)
    assert stop.value.code == 1 and backend._quota_exhausted.is_set()
    assert sum(scnet_waits) == pytest.approx(6 * 3600) and not sleeps
    assert (tmp_path / "results.jsonl").read_bytes() == b""
    assert backend.get_token_summary()["_total"]["calls"] == 0
