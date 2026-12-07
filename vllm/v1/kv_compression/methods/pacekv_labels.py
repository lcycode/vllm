# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Align structured message ownership with the tokenizer's actual rendered prompt."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from bisect import bisect_right
from collections import OrderedDict

from vllm.exceptions import VLLMValidationError

from ..markers import QWEN_MARKERS

_MAX_PREFIX_CACHE = 64
_CACHE_LOCK = threading.Lock()
_PREFIX_CACHE: OrderedDict[bytes, tuple[str, int, int, dict[str, int], bool, tuple]] = (
    OrderedDict()
)


def _chained_digests(messages: list[dict], markers: tuple[str, ...]) -> list[bytes]:
    """Compute cumulative 16-byte message-prefix digests for cache lookup."""
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(json.dumps(markers, ensure_ascii=False).encode("utf-8"))
    digests: list[bytes] = []
    for msg in messages:
        payload = (
            msg.get("role"),
            msg.get("content"),
            msg.get("tool_call_id"),
            msg.get("tool_calls"),
            msg.get("name"),
            msg.get("reasoning_content"),
            msg.get("reasoning"),
        )
        hasher.update(b"\x1e")
        hasher.update(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode(
                "utf-8"
            )
        )
        digests.append(hasher.digest())
    return digests


def _lookup_checkpoint(
    messages: list[dict], digests: list[bytes], full: str, render
) -> tuple[int, int, int, dict[str, int], bool, list]:
    """Resume from the longest cached message prefix verified under `render`."""
    if len(messages) < 2:
        return 0, 0, 0, {}, False, []
    for count in range(len(messages) - 1, 0, -1):
        key = digests[count - 1]
        with _CACHE_LOCK:
            entry = _PREFIX_CACHE.get(key)
            if entry is not None:
                _PREFIX_CACHE.move_to_end(key)
        if entry is None:
            continue
        prefix_str, cursor, step, calls, previous_call, cached_spans = entry
        if not full.startswith(prefix_str):
            continue
        try:
            rendered = render(messages[:count], False)
        except (ValueError, VLLMValidationError):
            continue
        if rendered == prefix_str:
            return (
                count,
                cursor,
                step,
                dict(calls),
                previous_call,
                list(cached_spans),
            )
    return 0, 0, 0, {}, False, []


def _store_checkpoint(
    key: bytes,
    prefix_str: str,
    cursor: int,
    step: int,
    calls: dict[str, int],
    previous_call: bool,
    spans: list,
) -> None:
    snapshot = (
        prefix_str,
        cursor,
        step,
        dict(calls),
        previous_call,
        tuple(spans),
    )
    with _CACHE_LOCK:
        _PREFIX_CACHE[key] = snapshot
        _PREFIX_CACHE.move_to_end(key)
        while len(_PREFIX_CACHE) > _MAX_PREFIX_CACHE:
            _PREFIX_CACHE.popitem(last=False)


def prompt_layout(tokenizer, ids, messages, render, markers=QWEN_MARKERS):
    """Return compact [exclusive logical end, kind, owning decision] runs.

    Initial system/developer/user instructions (before the first assistant turn)
    and later system/developer reminders are marked fixed. Post-assistant user
    messages (e.g., bash/tool outputs serialized as user turns) are nonfixed.
    """
    action_start, action_end, think_start, think_end = markers
    regions = re.compile(
        rf"(?P<reasoning>{re.escape(think_start)}.*?(?:{re.escape(think_end)}|$))"
        rf"|(?P<tool_call>{re.escape(action_start)}.*?(?:{re.escape(action_end)}|$))",
        re.DOTALL,
    )
    full = render(messages, True)
    try:
        encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    except NotImplementedError:  # slow tokenizer without verified offsets
        return [[len(ids), "fixed", 0]] if ids else []
    if encoded["input_ids"] != list(ids):
        # Truncation/BOS conventions can destroy offset alignment. Protect the
        # ambiguous prompt rather than accidentally evicting user instructions.
        return [[len(ids), "fixed", 0]] if ids else []

    digests = _chained_digests(messages, tuple(markers)) if messages else []
    start_idx, cursor, step, calls, previous_call, spans = _lookup_checkpoint(
        messages, digests, full, render
    )
    ambiguous = ambiguous_fixed = False
    latest_checkpoint = None

    for i in range(start_idx, len(messages)):
        msg = messages[i]
        role = msg["role"]
        is_fixed_role = role in ("system", "developer") or (
            role == "user" and step == 0
        )
        is_call = role == "assistant" and bool(msg.get("tool_calls"))
        if role == "assistant":
            # Responses may serialize parallel calls into adjacent assistant items.
            if not (previous_call and is_call):
                step += 1
            for call in msg.get("tool_calls") or ():
                if call.get("id"):
                    calls[call["id"]] = step
        previous_call = is_call
        try:
            prefix = render(messages[: i + 1], False)
        except (ValueError, VLLMValidationError):
            # Some templates can render the complete chat but require a user
            # message or all parallel tool results before a prefix is valid.
            ambiguous = True
            ambiguous_fixed |= is_fixed_role
            continue
        exact_prefix = False
        if full.startswith(prefix):
            end = len(prefix)
            exact_prefix = True
        else:
            # A trailing turn terminator is rewritten for grouped tool outputs.
            body = prefix.rsplit("<|im_end|>", 1)[0]
            if body != prefix and full.startswith(body):
                end = len(body)
            else:
                ambiguous = True
                ambiguous_fixed |= is_fixed_role
                continue
        if end <= cursor:
            continue
        owner = calls.get(msg.get("tool_call_id"), step) if role == "tool" else step
        if is_fixed_role:
            kind = "fixed"
        elif role == "user":
            kind = "user"
        elif role == "tool":
            kind = "tool_result" if msg.get("tool_call_id") in calls else "unknown"
        elif role == "assistant":
            kind = "answer"
        else:
            kind = "unknown"
        if ambiguous:
            kind = "fixed" if ambiguous_fixed or kind == "fixed" else "unknown"
        if role == "assistant" and kind == "answer":
            for match in regions.finditer(full, cursor, end):
                if match.start() > cursor:
                    spans.append((match.start(), "answer", owner))
                spans.append((match.end(), match.lastgroup, owner))
                cursor = match.end()
        if cursor < end:
            spans.append((end, kind, owner))
        cursor = end
        if exact_prefix and not ambiguous:
            latest_checkpoint = (
                digests[i],
                prefix,
                cursor,
                step,
                calls,
                previous_call,
                spans,
            )
        ambiguous = ambiguous_fixed = False

    if latest_checkpoint is not None:
        _store_checkpoint(*latest_checkpoint)

    # The assistant generation prefix opens the next decision, sometimes with
    # a template-supplied <think>. It belongs to the model, not the last tool.
    if cursor < len(full):
        suffix = full[cursor:]
        kind = (
            "reasoning"
            if suffix.rfind(think_start) > suffix.rfind(think_end)
            else "unknown"
        )
        spans.append((len(full), "fixed" if ambiguous_fixed else kind, step + 1))

    ends = [s[0] for s in spans]
    runs = []
    span_idx = 0
    last_span = len(spans) - 1
    for n, (lo, hi) in enumerate(encoded["offset_mapping"], 1):
        if span_idx > 0 and lo < ends[span_idx - 1]:
            span_idx = min(bisect_right(ends, lo), last_span)
        else:
            while span_idx < last_span and ends[span_idx] <= lo:
                span_idx += 1
        first = span_idx
        hi_pos = max(lo, hi - 1)
        if hi_pos < lo:
            last = first
        else:
            last = first
            while last < last_span and ends[last] <= hi_pos:
                last += 1
        _, kind, owner = spans[last]
        if first != last:
            kind = (
                "fixed"
                if any(s[1] == "fixed" for s in spans[first : last + 1])
                else "unknown"
            )
        if runs and runs[-1][1:] == [kind, owner]:
            runs[-1][0] = n
        else:
            runs.append([n, kind, owner])
    return runs
