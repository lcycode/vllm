# SPDX-License-Identifier: Apache-2.0
"""Per-request forward limits. All offsets here are logical and exclusive."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal, NotRequired, Required

from typing_extensions import TypedDict

KINDS = {"fixed", "tool_result", "tool_call", "answer", "reasoning", "unknown"}


class ScheduleOptions(TypedDict):
    """Public forward-limit contract shared by policies and the scheduler.

    capacity is the maximum resident token count, including protected tokens.
    The next boundary is expressed in logical token positions; it is not a
    resident index or a page count. Built-in policies validate their settings
    before returning this record. TypedDict does not validate custom policies
    at runtime.

    watermark needs initial, the first logical trigger, and window, the number
    of recent completed steps protected from early checks. step also needs
    window; its initial boundary is capacity. turn_end needs neither optional
    field and sets early=False: prompt-span transitions never finish a turn.
    warmup is optional legacy metadata for the full-retention threshold; the
    policy still owns survivor selection and budget formulas.
    """

    trigger: Required[Literal["watermark", "step", "turn_end"]]
    capacity: Required[int]
    early: Required[bool]
    initial: NotRequired[int]
    window: NotRequired[int]
    warmup: NotRequired[int]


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
    options: ScheduleOptions
    next_event: int
    early: bool
    layout: list

    # Boundary and new step are known before allocating pages, including on
    # admission. A late result belonging to an older step never rewinds time.
    def __post_init__(self):
        self.transitions = {}
        self.first_eligible = None
        if self.options["trigger"] == "turn_end":
            # Replaying role spans or chunking a tool result is not a new
            # model decision. Only the hard capacity can split this forward.
            self.boundaries = []
            return
        current = 0
        oldest = None
        start = 0
        for end, kind, owner in self.layout:
            if owner > current:
                self.transitions[start] = owner
                current = owner
            if kind != "fixed":
                oldest = owner if oldest is None else min(oldest, owner)
            if (
                self.first_eligible is None
                and oldest is not None
                and oldest < current - self.options["window"]
            ):
                self.first_eligible = start
            start = end
        self.boundaries = sorted(self.transitions)

    def boundary(self, start, n):
        limit = self.next_event
        if self.early and self.first_eligible is not None:
            limit = min(limit, max(start + 1, self.first_eligible + 1))
        if self.options["trigger"] == "step":
            i = bisect_right(self.boundaries, start)
            if i < len(self.boundaries):
                limit = min(limit, self.boundaries[i])
        return min(n, limit - start)

    def reason(self, end):
        if end == self.next_event:
            return "watermark" if self.options["trigger"] == "watermark" else "capacity"
        if self.options["trigger"] == "step" and end in self.transitions and end:
            return "step"
        if self.early and self.first_eligible is not None and end > self.first_eligible:
            return "early"
        return None
