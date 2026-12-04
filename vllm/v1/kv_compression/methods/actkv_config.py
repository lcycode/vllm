# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Hyperparameters. Defaults match Section 8.1 of the ActKV paper (arXiv:2609.31395)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvictionConfig:
    # Algorithm 1
    decay: float = 0.5  # lambda, keep-score decay per compression step
    top_p: float = (
        0.90  # hit threshold: entries in the top-p attention mass of the action region
    )
    # Reduce KV heads into one token score and keep mask per layer. The paper
    # compacts all heads together. The implementation supports mean and max.
    head_reduce: str = "mean"


@dataclass
class BudgetConfig:
    # Algorithm 2
    top_k: int = 20  # top-k tokens used for token-level confidence
    window: int = 64  # sliding window w for min pooling
    stride: int = 8  # stride s
    bottom_pct: float = 10.0  # keep bottom b% of pooled values
    init_budget: int = 512  # starting budget (entries)
    scale_up: float = 1.75
    upper: int = 30_000
    # Extension (not in the paper): allow the budget to shrink again when confidence
    # keeps rising.
    bidirectional: bool = False
    shrink_patience: int = 3  # consecutive positive-slope compressions before shrinking
    shrink_slope: float = 0.0  # slope must exceed this to count as "rising"
    scale_down: float = 1.75
    lower: int = 256
