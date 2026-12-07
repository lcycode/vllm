# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""PaceKV options: turn observation window and block-granular logarithmic budget."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields


def _is_pos_int(value: object) -> bool:
    return type(value) is int and value >= 1


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_real_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


@dataclass
class TurnBudgetConfig:
    recent_turns: int = 3  # protected recent interaction turns (T)
    history_blocks: int = 16  # logarithmic budget scale in physical blocks (B_0)
    watermark_ratio: float | None = 2.0  # intra-step OOM guard multiple of B(M)
    capacity: int | None = None  # resident slots, including fixed messages
    ranking: str = "attention"
    stride: int = 16
    layer_stride: int = 2
    measure: bool = False

    def __post_init__(self):
        if not (
            _is_pos_int(self.history_blocks)
            and _is_pos_int(self.stride)
            and _is_pos_int(self.layer_stride)
        ):
            raise ValueError(
                "history_blocks, stride, and layer_stride must be positive integers"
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
        if self.ranking not in ("attention", "recency"):
            raise ValueError("ranking must be 'attention' or 'recency'")

    def raw_budget_blocks(self, blocks: int) -> float:
        base = self.history_blocks
        if blocks <= base:
            return float(blocks)
        return base * (1.0 + math.log1p((blocks - base) / base))

    def budget_blocks(self, blocks: int) -> int:
        base = self.history_blocks
        if blocks <= base:
            return blocks
        return base + math.floor(base * math.log1p((blocks - base) / base))

    def watermark_blocks(self, total_blocks: int) -> int | None:
        if self.watermark_ratio is None or total_blocks <= self.history_blocks:
            return None
        scaled = math.ceil(self.watermark_ratio * self.raw_budget_blocks(total_blocks))
        return max(self.budget_blocks(total_blocks) + 1, scaled)

    def next_watermark_delta(
        self,
        nonfixed_seen: int,
        resident_nonfixed: int,
        block_size: int,
        max_delta: int,
    ) -> int | None:
        """Smallest forward delta in [1, max_delta) crossing the safety watermark."""
        if self.watermark_ratio is None or max_delta <= 1:
            return None

        base_tokens = self.history_blocks * block_size
        first = max(1, base_tokens + 1 - nonfixed_seen)
        if first >= max_delta:
            return None

        evicted = nonfixed_seen - resident_nonfixed
        max_seen = nonfixed_seen + max_delta - 1

        def crosses_block(m: int) -> bool:
            wm = self.watermark_blocks(m)
            if wm is None:
                return False
            return min(m * block_size, max_seen) - evicted >= wm * block_size

        def first_delta(m: int) -> int:
            wm = self.watermark_blocks(m)
            assert wm is not None
            block_lo = max(first, (m - 1) * block_size + 1 - nonfixed_seen)
            return max(block_lo, wm * block_size - resident_nonfixed)

        m_start = (nonfixed_seen + first + block_size - 1) // block_size
        if crosses_block(m_start):
            return first_delta(m_start)

        m_max = (max_seen + block_size - 1) // block_size
        m_full = max_seen // block_size
        lo = max(m_start, math.floor(self.watermark_ratio * self.history_blocks))

        if lo <= m_full and crosses_block(m_full):
            hi = m_full
            while lo < hi:
                mid = (lo + hi) // 2
                if crosses_block(mid):
                    hi = mid
                else:
                    lo = mid + 1
            return first_delta(lo)

        if m_max > m_full and m_max >= lo and crosses_block(m_max):
            return first_delta(m_max)
        return None

    def selected_layers(self, num_layers: int) -> tuple[int, ...]:
        if num_layers <= 0:
            return ()
        if num_layers == 1 or self.layer_stride == 1:
            return tuple(range(num_layers))
        return tuple(range(1, num_layers, self.layer_stride))


def pacekv_config(options: dict) -> TurnBudgetConfig:
    # Reject removed legacy or heuristic options explicitly.
    unknown = set(options) - {f.name for f in fields(TurnBudgetConfig)}
    if unknown:
        raise ValueError(f"unknown PaceKV options: {sorted(unknown)}")
    return TurnBudgetConfig(**options)
