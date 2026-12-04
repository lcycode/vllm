# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in request timing for the PaceKV SWE-bench evaluation service."""

import json
import os
import time
import uuid

ENABLED = os.getenv("PACEKV_SWE_REQUEST_TRACE") == "1"
PREFIX = "chatcmpl-swe-"
PROGRESS_INTERVAL = 5.0


def normalize_reasoning_history(data):
    """Accept Mini-SWE-agent's legacy assistant field for this service."""
    if not isinstance(data, dict) or not isinstance(
        messages := data.get("messages"), list
    ):
        return data
    normalized = []
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and message.get("reasoning") is None
            and isinstance(legacy := message.get("reasoning_content"), str)
        ):
            message = {**message, "reasoning": legacy}
        normalized.append(message)
    return {**data, "messages": normalized}


def trace_event(request_id: str, event: str, **fields) -> None:
    if not request_id.startswith(PREFIX):
        return
    row = {
        "event": event,
        # The engine adds a suffix to the external Chat Completions ID.
        "request_id": request_id[: len(PREFIX) + 32],
        "at": time.time(),
        **fields,
    }
    print("SWE_REQUEST " + json.dumps(row, separators=(",", ":")), flush=True)


class SWERequestTraceMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/v1/chat/completions"
        ):
            return await self.app(scope, receive, send)

        headers = dict(scope["headers"])
        session = headers.get(b"x-session-id")
        if not session:
            return await self.app(scope, receive, send)

        header_id = "swe-" + uuid.uuid4().hex
        request_id = "chatcmpl-" + header_id
        headers[b"x-request-id"] = header_id.encode("ascii")
        scoped_request = dict(scope, headers=list(headers.items()))
        status = None
        first_body = False
        completed = False
        disconnected = False
        probe_chunks = [] if session.startswith(b"pacekv__connectivity-1__") else None
        trace_event(
            request_id, "http_received", session_id=session[:256].decode("latin-1")
        )

        async def traced_receive():
            nonlocal disconnected, probe_chunks
            message = await receive()
            if probe_chunks is not None and message["type"] == "http.request":
                probe_chunks.append(message.get("body", b""))
                if not message.get("more_body"):
                    try:
                        payload = json.loads(b"".join(probe_chunks))
                    except ValueError:
                        payload = {}
                    probe_chunks = None
                    if isinstance(payload, dict) and isinstance(
                        history := payload.get("messages"), list
                    ):
                        assistants = [
                            m
                            for m in history
                            if isinstance(m, dict) and m.get("role") == "assistant"
                        ]
                        trace_event(
                            request_id,
                            "probe_reasoning_fields",
                            reasoning=sum(bool(m.get("reasoning")) for m in assistants),
                            reasoning_content=sum(
                                bool(m.get("reasoning_content")) for m in assistants
                            ),
                        )
            if (
                message["type"] == "http.disconnect"
                and not completed
                and not disconnected
            ):
                disconnected = True
                trace_event(request_id, "http_disconnected")
            return message

        async def traced_send(message):
            nonlocal status, first_body, completed
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
                trace_event(request_id, "http_headers", status=status)
            elif message["type"] == "http.response.body":
                if not first_body and message.get("body"):
                    first_body = True
                    trace_event(request_id, "http_first_body")
                if not message.get("more_body"):
                    completed = True
                    trace_event(request_id, "http_finished", status=status)

        try:
            await self.app(scoped_request, traced_receive, traced_send)
        finally:
            if not completed:
                trace_event(request_id, "http_incomplete", status=status)


class SWEEngineRequestProgress:
    def __init__(self):
        self.last_progress: dict[str, float] = {}

    def update(self, request_id: str, stats, prompt_tokens: int, finish_reason) -> None:
        if not request_id.startswith(PREFIX) or stats is None:
            return
        now = time.monotonic()
        previous = self.last_progress.get(request_id)
        fields = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": stats.num_generation_tokens,
        }
        if previous is None and stats.num_generation_tokens:
            self.last_progress[request_id] = now
            trace_event(request_id, "engine_first_token", **fields)
        elif (
            previous is not None
            and now - previous >= PROGRESS_INTERVAL
            and finish_reason is None
        ):
            self.last_progress[request_id] = now
            trace_event(request_id, "engine_progress", **fields)
        if finish_reason is not None:
            self.last_progress.pop(request_id, None)
            trace_event(
                request_id,
                "engine_finished",
                finish_reason=str(finish_reason),
                **fields,
            )

    def abort(self, request_id: str, stats) -> None:
        if request_id.startswith(PREFIX):
            self.last_progress.pop(request_id, None)
            trace_event(
                request_id,
                "engine_aborted",
                completion_tokens=stats.num_generation_tokens
                if stats is not None
                else None,
            )
