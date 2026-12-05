# SPDX-License-Identifier: Apache-2.0
"""Per-request forward limits. All offsets here are logical and exclusive."""

from dataclasses import dataclass

from typing_extensions import TypedDict

KINDS = {"fixed", "tool_result", "tool_call", "answer", "reasoning", "unknown"}


class ScheduleOptions(TypedDict):
    """Public forward-limit contract shared by policies and the scheduler.

    capacity is the maximum resident token count of one session, including
    protected tokens. The scheduler stops a forward at the logical position
    where the session reaches it and asks the policy for a "capacity"
    selection. Prompt chunks and span transitions never finish a turn.
    TypedDict does not validate custom policies at runtime.
    """

    capacity: int


def layout_for(request):
    return (request.sampling_params.extra_args or {}).get("kv_prompt_spans", [])


def validate_layout(spans, prompt_len):
    if not isinstance(spans, (list, tuple)):
        raise ValueError("kv_prompt_spans must be a sequence")
    previous = 0
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            raise ValueError("expected [exclusive end, kind, step]")
        end, kind, step = span
        if (
            type(end) is not int
            or not previous < end <= prompt_len
            or not isinstance(kind, str)
            or kind not in KINDS
            or type(step) is not int
            or step < 0
        ):
            raise ValueError("invalid kv_prompt_spans")
        previous = end
    if spans and previous != prompt_len:
        raise ValueError("kv_prompt_spans must cover the full input")


@dataclass
class ForwardLimit:
    """Logical position where the session's resident slots reach capacity."""

    next_event: int
    layout: list

    def boundary(self, start, n):
        return min(n, self.next_event - start)

    def reason(self, end):
        return "capacity" if end == self.next_event else None
