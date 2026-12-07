# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""PaceKV options: logarithmic history budget, turn window, and high-watermark."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

DEFAULT_TYPE_WEIGHTS: dict[str, float] = {
    "tool_call": 1.2,
    "tool_result": 1.0,
    "user": 1.0,
    "answer": 1.0,
    "unknown": 1.0,
    "reasoning": 0.35,
}


def _is_pos_int(value: object) -> bool:
    return type(value) is int and value >= 1


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_real_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


@dataclass
class TurnBudgetConfig:
    observation_window: int = 16384  # minimum protected nonfixed tokens (W)
    recent_turns: int = 3  # protected recent steps (0 = token window only)
    watermark_ratio: float | None = 2.0  # forced compaction multiple of B_W(n)
    capacity: int | None = None  # resident slots, including fixed messages
    query_mode: str = "stride"
    stride: int = 16
    layer_stride: int = 2
    ranking: str = "attention"
    step_decay: float = 0.95
    chunk_size: int = 16
    type_weights: dict[str, float] | None = None
    measure: bool = False

    def __post_init__(self):
        if not (
            _is_pos_int(self.observation_window)
            and _is_pos_int(self.stride)
            and _is_pos_int(self.layer_stride)
            and _is_pos_int(self.chunk_size)
        ):
            raise ValueError(
                "observation_window, stride, layer_stride, and chunk_size "
                "must be positive integers"
            )
        if not _is_nonneg_int(self.recent_turns):
            raise ValueError("recent_turns must be a nonnegative integer")
        if self.capacity is not None and not _is_pos_int(self.capacity):
            raise ValueError("capacity must be a positive integer")
        if self.watermark_ratio is not None:
            if (
                not _is_real_number(self.watermark_ratio)
                or float(self.watermark_ratio) <= 1.0
            ):
                raise ValueError(
                    "watermark_ratio must be a finite number > 1.0 or None"
                )
            self.watermark_ratio = float(self.watermark_ratio)
        if (
            not _is_real_number(self.step_decay)
            or not 0.0 < float(self.step_decay) <= 1.0
        ):
            raise ValueError("step_decay must be in (0.0, 1.0]")
        self.step_decay = float(self.step_decay)
        if self.query_mode not in ("tool", "all", "stride") or self.ranking not in (
            "attention",
            "recency",
        ):
            raise ValueError("invalid query_mode or ranking")
        merged = dict(DEFAULT_TYPE_WEIGHTS)
        if self.type_weights is not None:
            if not isinstance(self.type_weights, dict):
                raise ValueError("type_weights must be a mapping")
            unknown = set(self.type_weights) - set(DEFAULT_TYPE_WEIGHTS)
            if unknown:
                raise ValueError(f"unknown type_weights keys: {sorted(unknown)}")
            for key, raw in self.type_weights.items():
                if not _is_real_number(raw) or float(raw) < 0.0:
                    raise ValueError(
                        f"type_weights[{key!r}] must be a finite number >= 0"
                    )
                merged[key] = float(raw)
        self.resolved_weights = merged

    def raw_budget(self, nonfixed: int) -> float:
        window = self.observation_window
        if nonfixed <= window:
            return float(nonfixed)
        return window * (1.0 + math.log1p((nonfixed - window) / window))

    def budget(self, nonfixed: int) -> int:
        window = self.observation_window
        if nonfixed <= window:
            return nonfixed
        return window + math.floor(window * math.log1p((nonfixed - window) / window))

    def watermark_limit(self, nonfixed: int, block_size: int = 1) -> int | None:
        if self.watermark_ratio is None or nonfixed <= self.observation_window:
            return None
        scaled = math.ceil(self.watermark_ratio * self.raw_budget(nonfixed))
        return max(self.budget(nonfixed) + block_size, scaled)

    def next_watermark_delta(
        self,
        nonfixed_seen: int,
        resident_nonfixed: int,
        block_size: int,
        max_delta: int,
    ) -> int | None:
        """Smallest forward delta in [1, max_delta) crossing the soft high-watermark."""
        if self.watermark_ratio is None or max_delta <= 1:
            return None

        def reached(delta: int) -> bool:
            limit = self.watermark_limit(nonfixed_seen + delta, block_size)
            return limit is not None and (resident_nonfixed + delta) >= limit

        first = max(1, self.observation_window + 1 - nonfixed_seen)
        if first >= max_delta:
            return None
        if reached(first):
            lo, hi = 1, first
        else:
            # In (W, ratio * W), ratio * B_W(n) grows faster than linear append,
            # so a crossing not already active at `first` can only start past the knee.
            knee = max(
                first,
                math.floor(self.watermark_ratio * self.observation_window)
                - nonfixed_seen,
            )
            hi = max_delta - 1
            if knee > hi or not reached(hi):
                return None
            lo = knee
        while lo < hi:
            mid = (lo + hi) // 2
            if reached(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo

    def selected_layers(self, num_layers: int) -> tuple[int, ...]:
        if num_layers <= 0:
            return ()
        if num_layers == 1 or self.layer_stride == 1:
            return tuple(range(num_layers))
        return tuple(range(1, num_layers, self.layer_stride))


def pacekv_config(options: dict) -> TurnBudgetConfig:
    # Configs of the removed legacy policy used other names, including a
    # step-count "window" and "curves". Reject them instead of reinterpreting.
    unknown = set(options) - {f.name for f in fields(TurnBudgetConfig)}
    if unknown:
        raise ValueError(f"unknown PaceKV options: {sorted(unknown)}")
    return TurnBudgetConfig(**options)
