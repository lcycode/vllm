# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Turn-end log budgets and the original typed watermark configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

KINDS = ("tool_use", "reasoning", "answer", "unknown")
TOOL = {"tool_call", "tool_result"}


def category(kind):
    return "tool_use" if kind in TOOL else kind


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


@dataclass(frozen=True)
class Curve:
    maximum: float = 0.75
    scale: float = 4096

    def __post_init__(self):
        if (
            not 0 <= self.maximum < 1
            or not math.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ValueError(
                "curve requires 0 <= maximum < 1 and positive finite scale"
            )


@dataclass
class ProgressiveConfig:
    warmup: int = 4096
    initial_watermark: int = 8192
    capacity: int = 16384
    headroom: int = 2048
    growth: float = 1024  # watermark increment at the turning point
    length_scale: float = 8192  # turning point in logical tokens
    window: int = 2
    query_mode: str = "tool"
    stride: int = 8
    ranking: str = "attention"
    trigger: str = "watermark"
    early: bool = False
    fixed_ratio: float | None = None
    shared_curve: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    measure: bool = False
    curvature: float | None = None  # defaults to 1 / length_scale

    def __post_init__(self):
        for name in (
            "warmup",
            "initial_watermark",
            "capacity",
            "headroom",
            "window",
            "stride",
        ):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 0 <= self.warmup < self.initial_watermark <= self.capacity:
            raise ValueError("require 0 <= warmup < initial_watermark <= capacity")
        if (
            not 1 <= self.headroom <= self.initial_watermark
            or self.window < 0
            or self.stride < 1
        ):
            raise ValueError("invalid headroom, window or stride")
        if (
            not math.isfinite(self.growth)
            or self.growth < 0
            or not math.isfinite(self.length_scale)
            or self.length_scale <= 0
        ):
            raise ValueError("invalid watermark growth or length_scale")
        if self.curvature is None:
            self.curvature = 1 / self.length_scale
        elif not math.isfinite(self.curvature) or self.curvature < 0:
            raise ValueError("watermark curvature must be finite and nonnegative")
        if self.query_mode not in ("tool", "all", "stride") or self.ranking not in (
            "attention",
            "recency",
        ):
            raise ValueError("invalid query_mode or ranking")
        if self.trigger not in ("watermark", "step"):
            raise ValueError("trigger must be watermark or step")
        if self.fixed_ratio is not None and not 0 <= self.fixed_ratio < 1:
            raise ValueError("fixed_ratio must be in [0, 1)")
        if self.curves.keys() - set(KINDS[:-1]):
            raise ValueError("per-type curves support tool_use, reasoning and answer")
        self.by_kind = {
            k: Curve(**(self.shared_curve | self.curves.get(k, {}))) for k in KINDS
        }

    def ratio(self, kind, logical):
        age = logical if self.early else max(0, logical - self.warmup)
        if kind == "fixed" or not age:
            return 0.0
        if self.fixed_ratio is not None:
            return self.fixed_ratio
        curve = self.by_kind[kind]
        return curve.maximum * age / (age + curve.scale)

    def watermark(self, logical, protected):
        slope = self.growth / self.length_scale
        if logical <= self.length_scale or self.curvature == 0:
            increment = slope * logical
        else:
            tail = logical - self.length_scale
            increment = self.growth + slope * (
                math.log1p(self.curvature * tail) / self.curvature
            )
        normal = self.initial_watermark + math.floor(increment)
        return min(self.capacity, max(normal, protected + self.headroom))


def pacekv_config(options):
    # Frozen experiment configs used 'window' in whole steps, and specific
    # watermark/ratio fields. Never reinterpret those as a token window.
    legacy_fields = ProgressiveConfig.__dataclass_fields__.keys() - (
        TurnBudgetConfig.__dataclass_fields__.keys()
    )
    if legacy_fields.intersection(options):
        if "observation_window" in options:
            raise ValueError(
                "cannot combine observation_window with legacy PaceKV options"
            )
        return ProgressiveConfig(**options)
    return TurnBudgetConfig(**options)


def quotas(original, resident, ratios, available):
    target = {}
    for kind in KINDS:
        n = original[kind]
        # ceil((1-r)*n) = n-floor(r*n). Correct one ULP of multiplication
        # error at an integer boundary (e.g. .58*100); r<1 keeps at least one.
        evicted = math.floor(math.nextafter(ratios[kind] * n, math.inf))
        target[kind] = min(resident[kind], max(int(n > 0), n - evicted))
    total = sum(target.values())
    if total <= available:
        return target, target.copy()
    # Exact integer largest remainders. Tuple order settles equal remainders.
    parts = {k: divmod(target[k] * available, total) for k in KINDS}
    assigned = {k: q for k, (q, _) in parts.items()}
    for k in sorted(KINDS, key=lambda k: -parts[k][1])[
        : available - sum(assigned.values())
    ]:
        assigned[k] += 1
    return target, assigned
