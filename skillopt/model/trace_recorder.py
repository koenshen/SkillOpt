"""Optional OpenAI-compatible call traces. Set LLM_TRACE_DIR per experiment."""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

_write_lock = threading.Lock()
# Only the model payload is relevant. Never serialize the client, headers or config.
_REQUEST_FIELDS = (
    "model", "messages", "max_tokens", "temperature", "tools", "tool_choice",
)


def _serialize(value: Any) -> Any:
    if isinstance(value, SimpleNamespace):
        return vars(value)
    return value.model_dump(exclude_unset=True)


def _append(path: Path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, default=_serialize, separators=(",", ":")) + "\n"
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as stream:
            stream.write(line)


def record_success(directory: str, role: str, stage: str, request: dict, response: Any) -> None:
    """Observe the SDK result without modifying it or the trainer's usage receipt."""
    try:
        choice = response.choices[0]
        message = choice.message
        thinking = getattr(message, "reasoning_content", None)
        if thinking is None:
            thinking = getattr(message, "reasoning", None)
        answer = {
            "content": message.content,
            "reasoning_content": thinking,
            "finish_reason": getattr(choice, "finish_reason", None),
        }
        for field in ("reasoning_details", "thinking", "tool_calls", "refusal"):
            value = getattr(message, field, None)
            if value is not None:
                answer[field] = value
        record = {
            "call_id": uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": "SkillOpt",
            "model": getattr(response, "model", None) or request["model"],
            "response_id": getattr(response, "id", None),
            "role": role,
            "stage": stage,
            "request": {k: request[k] for k in _REQUEST_FIELDS if k in request},
            "response": answer,
            "usage": getattr(response, "usage", None),
        }
        _append(Path(directory) / f"{role}.jsonl", record)
    except Exception as exc:
        # Even a failed log handler must not turn a paid response into a retry.
        try:
            logging.getLogger(__name__).warning("LLM trace write failed (%s): %s", role, type(exc).__name__)
        except Exception:
            pass
