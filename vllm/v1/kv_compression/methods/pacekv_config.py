# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""PaceKV options: a logarithmic history budget checked at turn ends."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields


@dataclass
class TurnBudgetConfig:
    observation_window: int = 16384  # nonfixed logical tokens
    capacity: int | None = None  # resident slots, including fixed messages
    query_mode: str = "stride"
    stride: int = 8
    ranking: str = "attention"
    measure: bool = False

    def __post_init__(self):
        for value in (self.observation_window, self.stride):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "observation_window and stride must be positive integers"
                )
        if self.capacity is not None and (
            type(self.capacity) is not int or self.capacity < 1
        ):
            raise ValueError("capacity must be a positive integer")
        if self.query_mode not in ("tool", "all", "stride") or self.ranking not in (
            "attention",
            "recency",
        ):
            raise ValueError("invalid query_mode or ranking")

    def budget(self, nonfixed: int) -> int:
        window = self.observation_window
        if nonfixed <= window:
            return nonfixed
        return window + math.floor(window * math.log1p((nonfixed - window) / window))


def pacekv_config(options: dict) -> TurnBudgetConfig:
    # Configs of the removed watermark policy used other names, including a
    # step-count "window". Reject them instead of reinterpreting their values.
    unknown = set(options) - {f.name for f in fields(TurnBudgetConfig)}
    if unknown:
        raise ValueError(f"unknown PaceKV options: {sorted(unknown)}")
    return TurnBudgetConfig(**options)
