# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Passive per-token physical KV cache tracing for native vLLM Schedulers.

Subclasses vLLM's native Scheduler / AsyncScheduler without changing allocation,
prefix caching, CUDA Graphs, TP, DP, or async scheduling. Reads only CPU page
tables on the scheduler side and emits the same kv-events JSONL schema (with
lossless turn_end.kv_trace) consumed by pacekv.summarize.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .event_log import (
    KVEventLog,
    event_log_path_for_rank,
    resolve_tracing_event_log_path,
)

_FINISHED_OK_STATUSES = frozenset({"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"})


def _request_session_id(request: Any) -> str | None:
    sp = getattr(request, "sampling_params", None)
    extra = (getattr(sp, "extra_args", None) if sp is not None else None) or {}
    identity = extra.get("kv_session") or getattr(request, "session_id", None)
    return identity if isinstance(identity, str) and identity else None


def _is_recurrent_spec(spec: Any) -> bool:
    return hasattr(spec, "mamba_type") or type(spec).__name__ == "MambaSpec"


@dataclass
class _TraceState:
    session_id: str | None
    prompt_tokens: int
    reused_tokens: int
    committed_output_tokens: int = 0
    last_logical: int = 0
    peak_resident: int = 0
    peak_full_bytes: int = 0
    peak_recurrent_bytes: int = 0
    peak_total_bytes: int = 0
    last_counts: list[int] = field(default_factory=list)
    last_full_bytes: int = 0
    last_recurrent_bytes: int = 0
    kv_trace: list[list[int]] = field(default_factory=list)
    trace_last: tuple[int, int] | None = None


class _KVTracingMixin:
    """Mixin that records lossless per-token physical KV occupancy on CPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        parallel = self.parallel_config
        self._dp_rank = int(getattr(parallel, "data_parallel_rank", 0))
        self._dp_size = int(getattr(parallel, "data_parallel_size", 1))
        tp_size = int(getattr(parallel, "tensor_parallel_size", 1))
        pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
        rank_multiplier = max(1, tp_size * pp_size)

        self._group_page_bytes: list[int] = []
        self._group_is_recurrent: list[bool] = []
        for group in self.kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            self._group_is_recurrent.append(_is_recurrent_spec(spec))
            self._group_page_bytes.append(
                int(spec.page_size_bytes) * len(group.layer_names) * rank_multiplier
            )

        log_path = event_log_path_for_rank(
            resolve_tracing_event_log_path(self.vllm_config),
            self._dp_rank,
            self._dp_size,
        )
        self.event_log = KVEventLog(log_path)
        self._trace_active: dict[str, _TraceState] = {}
        self._trace_inflight: dict[int, dict[str, tuple[list[int], int, int]]] = {}
        self._trace_step_snapshots: dict[str, tuple[list[int], int, int]] = {}

    def _trace_page_counts(self, req_id: str) -> list[int]:
        managers = self.kv_cache_manager.coordinator.single_type_managers
        counts: list[int] = []
        for manager in managers:
            blocks = manager.req_to_blocks.get(req_id, ())
            # Count unique non-null physical blocks so freed/null slots in
            # recurrent or sliding-window tables are never overcounted.
            counts.append(len({b.block_id for b in blocks if not b.is_null}))
        return counts

    def _trace_bytes_for_counts(self, counts: list[int]) -> tuple[int, int]:
        full_bytes = 0
        recurrent_bytes = 0
        for count, page_bytes, is_recurrent in zip(
            counts, self._group_page_bytes, self._group_is_recurrent
        ):
            total = count * page_bytes
            if is_recurrent:
                recurrent_bytes += total
            else:
                full_bytes += total
        return full_bytes, recurrent_bytes

    def _trace_commit_outputs(self, req_id: str, request: Any) -> None:
        state = self._trace_active.get(req_id)
        if state is None:
            return
        snapshot = self._trace_step_snapshots.get(req_id)
        if snapshot is None:
            return
        confirmed = int(request.num_output_tokens)
        if confirmed <= state.committed_output_tokens:
            return
        counts, full_bytes, recurrent_bytes = snapshot
        first_logical = state.prompt_tokens + state.committed_output_tokens
        last_logical = state.prompt_tokens + confirmed - 1
        total_bytes = full_bytes + recurrent_bytes
        state.peak_resident = max(state.peak_resident, last_logical)
        state.peak_full_bytes = max(state.peak_full_bytes, full_bytes)
        state.peak_recurrent_bytes = max(state.peak_recurrent_bytes, recurrent_bytes)
        state.peak_total_bytes = max(state.peak_total_bytes, total_bytes)
        trace_key = (full_bytes, recurrent_bytes)
        if trace_key != state.trace_last:
            state.kv_trace.append(
                [first_logical, first_logical, full_bytes, recurrent_bytes]
            )
            state.trace_last = trace_key
        state.committed_output_tokens = confirmed
        state.last_logical = last_logical
        state.last_counts = counts
        state.last_full_bytes = full_bytes
        state.last_recurrent_bytes = recurrent_bytes

    def schedule(self, throttle_prefills: bool = False):
        output = super().schedule(throttle_prefills=throttle_prefills)
        if not self.event_log.enabled:
            return output
        for new_req in output.scheduled_new_reqs:
            req_id = new_req.req_id
            if req_id in self._trace_active:
                # Preempted request re-entering RUNNING keeps its trace state
                # so already-confirmed output tokens are not double-counted.
                continue
            request = self.requests.get(req_id)
            if request is None:
                continue
            reused = int(new_req.num_computed_tokens)
            prompt = int(request.num_prompt_tokens)
            state = _TraceState(
                session_id=_request_session_id(request),
                prompt_tokens=prompt,
                reused_tokens=reused,
            )
            self._trace_active[req_id] = state
            self.event_log.emit(
                "start",
                req_id=req_id,
                session_id=state.session_id,
                dp_rank=self._dp_rank,
                cause="resume" if reused > 0 else "cold_or_branch",
                prompt_tokens=prompt,
                reused_tokens=reused,
                prefill_tokens=max(0, prompt - reused),
                resident_before=reused,
            )

        if output.num_scheduled_tokens:
            step_snapshots: dict[str, tuple[list[int], int, int]] = {}
            for req_id in output.num_scheduled_tokens:
                state = self._trace_active.get(req_id)
                if state is None:
                    continue
                counts = self._trace_page_counts(req_id)
                full_bytes, recurrent_bytes = self._trace_bytes_for_counts(counts)
                total_bytes = full_bytes + recurrent_bytes
                state.peak_full_bytes = max(state.peak_full_bytes, full_bytes)
                state.peak_recurrent_bytes = max(
                    state.peak_recurrent_bytes, recurrent_bytes
                )
                state.peak_total_bytes = max(state.peak_total_bytes, total_bytes)
                state.last_counts = counts
                state.last_full_bytes = full_bytes
                state.last_recurrent_bytes = recurrent_bytes
                step_snapshots[req_id] = (counts, full_bytes, recurrent_bytes)
            if step_snapshots:
                self._trace_inflight[id(output)] = step_snapshots
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if not self.event_log.enabled:
            return super().update_from_output(scheduler_output, model_runner_output)
        step_snapshots = self._trace_inflight.pop(id(scheduler_output), {})
        prev_snapshots = self._trace_step_snapshots
        self._trace_step_snapshots = step_snapshots
        try:
            outputs = super().update_from_output(scheduler_output, model_runner_output)
            for req_id in step_snapshots:
                request = self.requests.get(req_id)
                if request is not None:
                    self._trace_commit_outputs(req_id, request)
            return outputs
        finally:
            self._trace_step_snapshots = prev_snapshots

    def _preempt_request(
        self, request: Any, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        if self.event_log.enabled and (
            state := self._trace_active.get(request.request_id)
        ):
            self.event_log.emit(
                "preemption",
                req_id=request.request_id,
                session_id=state.session_id,
                dp_rank=self._dp_rank,
                logical_tokens=int(request.num_computed_tokens),
            )
        super()._preempt_request(request, timestamp, drop_stale_output)

    def _free_blocks(self, request: Any) -> None:
        if self.event_log.enabled:
            req_id = request.request_id
            self._trace_commit_outputs(req_id, request)
            state = self._trace_active.pop(req_id, None)
            if state is not None:
                status_name = getattr(request.status, "name", str(request.status))
                finished_ok = status_name in _FINISHED_OK_STATUSES
                if state.committed_output_tokens > 0:
                    logical_tokens = state.last_logical
                    resident_before = state.last_logical
                else:
                    logical_tokens = min(
                        int(request.num_computed_tokens),
                        max(0, state.prompt_tokens - 1),
                    )
                    resident_before = int(request.num_computed_tokens)
                peak_resident = max(state.peak_resident, resident_before)
                counts = state.last_counts
                self.event_log.emit(
                    "turn_end",
                    req_id=req_id,
                    session_id=state.session_id,
                    dp_rank=self._dp_rank,
                    status="finished" if finished_ok else "discarded",
                    finish_status=status_name,
                    prompt_tokens=state.prompt_tokens,
                    output_tokens=state.committed_output_tokens,
                    logical_tokens=logical_tokens,
                    resident_before=resident_before,
                    resident_after=resident_before if finished_ok else 0,
                    occupied_pages=counts,
                    occupied_pages_after=(
                        counts if finished_ok else [0] * len(counts)
                    ),
                    freed_pages=0,
                    released_pages=0,
                    full_bytes=state.last_full_bytes,
                    full_bytes_after=state.last_full_bytes if finished_ok else 0,
                    recurrent_bytes=state.last_recurrent_bytes,
                    turn_peak_resident=peak_resident,
                    peak_resident=peak_resident,
                    turn_peak_full_bytes=state.peak_full_bytes,
                    peak_full_bytes=state.peak_full_bytes,
                    peak_recurrent_bytes=state.peak_recurrent_bytes,
                    peak_total_bytes=state.peak_total_bytes,
                    kv_trace=state.kv_trace,
                )
        super()._free_blocks(request)


def __getattr__(name: str) -> Any:
    if name == "TracingScheduler":
        from vllm.v1.core.sched.scheduler import Scheduler

        cls = type(
            "TracingScheduler",
            (_KVTracingMixin, Scheduler),
            {"__module__": __name__},
        )
        globals()[name] = cls
        return cls
    if name == "TracingAsyncScheduler":
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        cls = type(
            "TracingAsyncScheduler",
            (_KVTracingMixin, AsyncScheduler),
            {"__module__": __name__},
        )
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
