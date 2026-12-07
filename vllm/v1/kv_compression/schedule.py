# SPDX-License-Identifier: Apache-2.0
"""Per-request forward limits. All offsets here are logical and exclusive."""

from collections import OrderedDict
from dataclasses import dataclass

from typing_extensions import TypedDict

MAX_BRANCHES_PER_SESSION = 4

KINDS = {
    "fixed",
    "user",
    "tool_result",
    "tool_call",
    "answer",
    "reasoning",
    "unknown",
}


class ScheduleOptions(TypedDict):
    """Public forward-limit contract shared by policies and the scheduler.

    capacity is the maximum resident token count of one session, including
    protected tokens. The scheduler stops a forward at the logical position
    where the session reaches its next policy or capacity boundary. Prompt
    chunks and span transitions never finish a turn. TypedDict does not
    validate custom policies at runtime.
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
    """Logical position where the session hits a watermark or capacity boundary."""

    next_event: int
    layout: list
    kind: str = "capacity"

    def boundary(self, start, n):
        return min(n, self.next_event - start)

    def reason(self, end):
        return self.kind if end == self.next_event else None

    def update(self, next_event: int | None, capacity_boundary: int) -> None:
        if next_event is None:
            return
        self.next_event = next_event
        self.kind = "watermark" if next_event < capacity_boundary else "capacity"


class IdlePool:
    """Bounded LRU snapshot pool preserving main branches across helper calls."""

    def __init__(self):
        self._entries: OrderedDict[int, tuple[object, object]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def __contains__(self, key: object) -> bool:
        return any(k == key for k, _ in self._entries.values())

    def __getitem__(self, key):
        snap = self.get(key)
        if snap is None:
            raise KeyError(key)
        return snap

    def __setitem__(self, key, snap) -> None:
        self._entries.pop(snap.handle, None)
        self._entries[snap.handle] = (key, snap)

    def get(self, key, default=None):
        if key is None:
            return default
        for k, snap in reversed(self._entries.values()):
            if k == key:
                return snap
        return default

    def candidates(self, key) -> list:
        if key is None:
            return []
        matches = [snap for k, snap in reversed(self._entries.values()) if k == key]
        matches.sort(key=lambda snap: len(snap.tokens), reverse=True)
        return matches

    def pop_snapshot(self, handle: int):
        return self._entries.pop(handle)

    def pop_oldest_for_key(self, key):
        for handle, (k, snap) in self._entries.items():
            if k == key:
                del self._entries[handle]
                return snap
        return None

    def count_for_key(self, key) -> int:
        return sum(1 for k, _ in self._entries.values() if k == key)

    def popitem(self, last: bool = True):
        _, item = self._entries.popitem(last=last)
        return item
