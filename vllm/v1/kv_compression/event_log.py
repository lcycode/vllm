# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Structured JSONL event logging for KV compression sessions and overhead."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EVENT_LOG_ENV = "VLLM_KV_COMPRESSION_EVENT_LOG"


def resolve_event_log_path(config: dict[str, Any]) -> str | None:
    """Resolve and validate the JSONL event-log path from config or environment."""
    if "event_log" in config:
        value = config["event_log"]
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("event_log must be a non-empty path string")
        return value.strip()
    env_value = os.environ.get(EVENT_LOG_ENV, "").strip()
    return env_value or None


class KVEventLog:
    """Append-only JSONL sink for KV session lifecycle and memory events."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._stream = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self.path.open("a", encoding="utf-8")

    @property
    def enabled(self) -> bool:
        return self._stream is not None

    def emit(self, event: str, **fields: Any) -> None:
        if self._stream is None:
            return
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            if self._stream is not None:
                self._stream.write(line)
                self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if self._stream is not None:
                self._stream.close()
                self._stream = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
