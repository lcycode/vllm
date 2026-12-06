# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Align structured message ownership with the tokenizer's actual rendered prompt."""

from __future__ import annotations

import re
from bisect import bisect_right

from vllm.exceptions import VLLMValidationError

from ..markers import QWEN_MARKERS


def prompt_layout(tokenizer, ids, messages, render, markers=QWEN_MARKERS):
    """Return compact [exclusive logical end, kind, owning decision] runs.

    Prefix rendering uses the same template and kwargs. In particular Qwen
    can rewrite prior thinking or group multiple tool results into a user turn.
    Only infer semantic subregions inside a verified message boundary.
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
    spans = []
    cursor = 0
    step = 0
    calls = {}
    previous_call = False
    ambiguous = ambiguous_fixed = False
    for i, msg in enumerate(messages):
        role = msg["role"]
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
            ambiguous_fixed |= role in ("system", "developer", "user")
            continue
        if full.startswith(prefix):
            end = len(prefix)
        else:
            # A trailing turn terminator is rewritten for grouped tool outputs.
            body = prefix.rsplit("<|im_end|>", 1)[0]
            if body != prefix and full.startswith(body):
                end = len(body)
            else:
                ambiguous = True
                ambiguous_fixed |= role in ("system", "developer", "user")
                continue
        if end <= cursor:
            continue
        owner = calls.get(msg.get("tool_call_id"), step) if role == "tool" else step
        kind = {
            "system": "fixed",
            "developer": "fixed",
            "user": "fixed",
            "tool": "tool_result",
            "assistant": "answer",
        }.get(role, "unknown")
        if role == "tool" and msg.get("tool_call_id") not in calls:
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
        ambiguous = ambiguous_fixed = False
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
    for n, (lo, hi) in enumerate(encoded["offset_mapping"], 1):
        first = min(bisect_right(ends, lo), len(spans) - 1)
        last = min(bisect_right(ends, max(lo, hi - 1)), len(spans) - 1)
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
