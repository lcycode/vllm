# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-parallel score synchronization and per-rank KV metric aggregation."""

from __future__ import annotations

from typing import Any

import torch

_SUMMED_BYTE_KEYS = (
    "full_bytes",
    "full_bytes_after",
    "recurrent_bytes",
    "turn_peak_full_bytes",
    "peak_full_bytes",
    "peak_recurrent_bytes",
    "peak_total_bytes",
)


def _tp_group():
    try:
        from vllm.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if not model_parallel_is_initialized():
            return None
        group = get_tp_group()
        return group if group.world_size > 1 else None
    except Exception:  # noqa: BLE001 - CPU tests run without distributed init
        return None


def tp_world_size() -> int:
    group = _tp_group()
    return group.world_size if group is not None else 1


def tp_all_reduce(tensor: torch.Tensor, op: str = "max") -> torch.Tensor:
    """All-reduce a score tensor across TP ranks so every rank picks identical slots."""
    group = _tp_group()
    if group is None:
        return tensor
    import torch.distributed as dist

    if op == "max":
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group.device_group)
        return tensor
    if op == "mean":
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group.device_group)
        tensor.div_(float(group.world_size))
        return tensor
    raise ValueError(f"Unsupported TP reduction op: {op}")


def require_uniform(values: list[Any], label: str) -> Any:
    """Verify every TP worker returned the same value and return it."""
    if not values:
        raise RuntimeError(f"{label} returned no worker results")
    first = values[0]
    if any(value != first for value in values[1:]):
        raise RuntimeError(f"{label} diverged across TP workers: {values!r}")
    return first


def _merge_rank_traces(traces: list[list[list[int]]]) -> list[list[int]]:
    """Sum physical KV bytes across TP ranks at every logical transition point."""
    non_empty = [trace for trace in traces if trace]
    if not non_empty:
        return []
    if len(non_empty) == 1:
        return [list(point) for point in non_empty[0]]

    # Fast path: all TP ranks observe identical transition logical positions.
    first = non_empty[0]
    if all(
        len(t) == len(first)
        and all(p[0] == q[0] and p[1] == q[1] for p, q in zip(t, first))
        for t in non_empty[1:]
    ):
        merged: list[list[int]] = []
        for idx, base in enumerate(first):
            full_sum = sum(int(t[idx][2]) for t in non_empty)
            rec_sum = sum(int(t[idx][3]) for t in non_empty)
            merged.append([int(base[0]), int(base[1]), full_sum, rec_sum])
        return merged

    # General fallback: step-function merge over sorted union of logical positions.
    positions = sorted({int(point[0]) for trace in non_empty for point in trace})
    cursors = [0] * len(non_empty)
    merged = []
    for pos in positions:
        resident = None
        full_sum = 0
        rec_sum = 0
        for rank_idx, trace in enumerate(non_empty):
            cursor = cursors[rank_idx]
            while cursor + 1 < len(trace) and int(trace[cursor + 1][0]) <= pos:
                cursor += 1
            cursors[rank_idx] = cursor
            point = trace[cursor]
            if int(point[0]) <= pos:
                if resident is None:
                    resident = int(point[1]) + (pos - int(point[0]))
                full_sum += int(point[2])
                rec_sum += int(point[3])
        if resident is not None:
            merged.append([pos, resident, full_sum, rec_sum])
    return merged


def aggregate_rank_metrics(rank_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-TP-rank KV telemetry into one replica-wide metrics record."""
    if not rank_metrics:
        return {}
    if len(rank_metrics) == 1:
        single = dict(rank_metrics[0])
        if "peak_total_bytes" not in single and (
            "full_bytes" in single or "recurrent_bytes" in single
        ):
            single["peak_total_bytes"] = int(single.get("full_bytes") or 0) + int(
                single.get("recurrent_bytes") or 0
            )
        return single

    combined = dict(rank_metrics[0])
    for key in _SUMMED_BYTE_KEYS:
        if any(key in m for m in rank_metrics):
            combined[key] = sum(int(m.get(key) or 0) for m in rank_metrics)
    if any("kv_trace" in m for m in rank_metrics):
        merged_trace = _merge_rank_traces(
            [m.get("kv_trace") or [] for m in rank_metrics]
        )
        combined["kv_trace"] = merged_trace
        if merged_trace:
            trace_peak = max(int(p[2]) + int(p[3]) for p in merged_trace)
            combined["peak_total_bytes"] = max(
                int(combined.get("peak_total_bytes") or 0), trace_peak
            )
    return combined
