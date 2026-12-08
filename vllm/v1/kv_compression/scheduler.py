# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exclusive, bounded turn snapshots on vLLM's existing block pool."""

import itertools
from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.request import Request, RequestStatus

from . import compression_config, worker
from .allocator import ResidentFullAttentionManager
from .markers import MarkerProfile, request_markers
from .monitoring.event_log import (
    KVEventLog,
    event_log_path_for_rank,
    resolve_event_log_path,
)
from .schedule import MAX_BRANCHES_PER_SESSION, ForwardLimit, IdlePool, layout_for
from .tp import aggregate_rank_metrics, require_uniform

logger = init_logger(__name__)
SessionKey = tuple[str | None, str] | tuple[str | None, str, MarkerProfile]


def _session_id(key: SessionKey | None) -> str | None:
    return key[1] if key is not None else None


def supports_compression(req: Request) -> bool:
    sp = req.sampling_params
    return not (
        sp is None
        or req.resumable
        or req.mm_features
        or req.lora_request
        or req.prompt_token_ids is None
        or req.prompt_embeds is not None
        or sp.prompt_logprobs is not None
        or sp.prompt_logprob_token_ids is not None
        or sp.skip_reading_prefix_cache
    )


def session_key(req: Request) -> SessionKey | None:
    if req.sampling_params is None:
        return None
    extra = req.sampling_params.extra_args or {}
    identity = extra.get("kv_session") or req.session_id
    if not isinstance(identity, str) or not identity:
        return None
    markers = request_markers(extra)
    if markers is not None:
        return req.cache_salt, identity, markers
    return req.cache_salt, identity


@dataclass
class Snapshot:
    handle: int  # worker-local policy state
    # Exact forwarded prefix. The final sampled token has no KV yet.
    tokens: list[int]
    protected: int
    retained: int
    blocks: list[list[KVCacheBlock]]
    limit: ForwardLimit | None = None


class SessionCacheManager(KVCacheManager):
    """Idle sessions own private pages which can be evicted under pressure."""

    def bind(self, rpc, config, *, dp_rank: int = 0, dp_size: int = 1):
        self.max_idle = config.get("max_idle_sessions", 16)
        self.protected_tokens = config.get("protected_tokens")
        if type(self.max_idle) is not int or self.max_idle < 1:
            raise ValueError("max_idle_sessions must be a positive integer")
        if self.protected_tokens is not None and (
            type(self.protected_tokens) is not int or self.protected_tokens < 0
        ):
            raise ValueError("protected_tokens must be a nonnegative integer")
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)
        self.rpc = rpc
        result = require_uniform(
            rpc(worker.initialize_worker, args=(config,)),
            "initialize_worker",
        )
        self.full_groups, self.schedule_options = (
            result if isinstance(result, (tuple, list)) else (result, None)
        )
        self.limits = {}
        self.num_evicted_tokens: dict[str, int] = {}
        managers = list(self.coordinator.single_type_managers)
        for gid in self.full_groups:
            native = managers[gid]
            assert type(native) is FullAttentionManager
            managers[gid] = ResidentFullAttentionManager(
                native, self.num_evicted_tokens
            )
        self.coordinator.single_type_managers = self.managers = tuple(managers)
        self.idle = IdlePool()
        self.claimed: dict[str, tuple[SessionKey, Snapshot]] = {}
        self.active: dict[str, tuple[SessionKey | None, int]] = {}
        self.needs_rebuild: set[str] = set()
        self.prefix_misses: dict[str, tuple[int, int]] = {}
        self.handles = itertools.count()
        self.event_log = KVEventLog(
            event_log_path_for_rank(
                resolve_event_log_path(config), self.dp_rank, self.dp_size
            )
        )
        self.initial_boundary_fn = None
        if self.schedule_options and isinstance(config.get("policy"), str):
            try:
                from vllm.utils.import_utils import resolve_obj_by_qualname

                policy_cls = resolve_obj_by_qualname(config["policy"])
                fn = getattr(policy_cls, "initial_forward_boundary", None)
                if callable(fn):
                    block_size = max(self.full_groups.values())
                    cap = self.schedule_options["capacity"]
                    opts = config.get("options", {})
                    self.initial_boundary_fn = lambda layout, prot: fn(
                        opts, block_size, cap, layout, prot
                    )
            except Exception:
                self.initial_boundary_fn = None

    def discard(
        self, snapshot, *, reason: str = "discard", session_id: str | None = None
    ):
        freed_pages = sum(len(blocks) for blocks in snapshot.blocks)
        for blocks in snapshot.blocks:
            self.block_pool.free_blocks(reversed(blocks))
        self.rpc(worker.discard_parked, args=(snapshot.handle,))
        self.event_log.emit(
            "idle_evict",
            session_id=session_id,
            dp_rank=self.dp_rank,
            reason=reason,
            logical_tokens=len(snapshot.tokens),
            retained_tokens=snapshot.retained,
            freed_pages=freed_pages,
        )

    def evict_oldest(self, reason: str = "pool_pressure"):
        if not self.idle:
            return False
        key, snapshot = self.idle.popitem(last=False)
        self.discard(snapshot, reason=reason, session_id=_session_id(key))
        return True

    def protected_length(self, request: Request, default: int) -> int:
        assert request.sampling_params is not None
        extra = request.sampling_params.extra_args or {}
        spans = layout_for(request)
        if spans and not self.schedule_options and spans[0][1] == "fixed":
            default = spans[0][0]
        count = min(
            request.num_prompt_tokens, extra.get("kv_protected_tokens", default)
        )
        if self.protected_tokens is not None:
            count = min(count, self.protected_tokens)
        return count

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        # Admission can be retried after a different branch parks a snapshot.
        self.limits.pop(request.request_id, None)
        self.prefix_misses.pop(request.request_id, None)
        if not supports_compression(request):
            return super().get_computed_blocks(request, max_cache_hit_length)
        key = session_key(request)
        candidates = self.idle.candidates(key)
        if not candidates or request.num_preemptions:
            return super().get_computed_blocks(request, max_cache_hit_length)
        ids = request.prompt_token_ids
        max_hit = request.get_max_cache_hit_length(max_cache_hit_length)
        snap = None
        for candidate in candidates:
            seen = len(candidate.tokens)
            # A new request needs at least one suffix token to produce fresh logits.
            if (
                ids is not None
                and len(ids) > seen
                and seen <= max_hit
                and self.protected_length(request, candidate.protected)
                == candidate.protected
                and self.compatible_layout(request, candidate)
                and ids[:seen] == candidate.tokens
            ):
                snap = candidate
                break
        if snap is None:
            shared, seen = max(
                (
                    next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(c.tokens, ids or ()))
                            if a != b
                        ),
                        min(len(c.tokens), len(ids or ())),
                    ),
                    len(c.tokens),
                )
                for c in candidates
            )
            self.prefix_misses[request.request_id] = (shared, seen)
            logger.info(
                "KV session prefix miss for request %s: matched=%d snapshot=%d",
                request.request_id,
                shared,
                seen,
            )
            return super().get_computed_blocks(request, max_cache_hit_length)

        seen = len(snap.tokens)
        if snap.limit is not None and snap.limit.next_event <= seen:
            # The previous turn could finish exactly at capacity without any
            # pending append. Only this matching suffix now requires headroom.
            if (
                self.reclaim_snapshot(
                    snap,
                    snap.limit.kind,
                    1,
                    session_id=_session_id(key),
                    req_id=request.request_id,
                )
                is None
            ):
                self.idle.pop_snapshot(snap.handle)
                self.discard(
                    snap,
                    reason="capacity_failed",
                    session_id=_session_id(key),
                )
                return super().get_computed_blocks(request, max_cache_hit_length)
            if snap.limit.next_event <= seen:
                return super().get_computed_blocks(request, max_cache_hit_length)

        req_id = request.request_id
        self.idle.pop_snapshot(snap.handle)
        for gid, manager in enumerate(self.managers):
            manager.req_to_blocks[req_id] = snap.blocks[gid]
            # v0.34 uses this registration to distinguish an already-owned
            # table from a new APC hit. Private snapshot pages have no hashes.
            manager.num_cached_block[req_id] = 0
        self.num_evicted_tokens[req_id] = seen - snap.retained
        self.claimed[req_id] = (key, snap)
        # These pages are already owned. Only the logical hit count is new.
        return self.empty_kv_cache_blocks, seen, 0

    def compatible_layout(self, request, snap):
        if snap.limit is None:
            return True
        old = snap.limit.layout
        new = layout_for(request)
        # Compare ownership over the shared previous prompt, ignoring differences
        # in run splitting. The last generation header may acquire an answer tag.
        i = j = 0
        while i < len(old) and j < len(new):
            a, b = old[i], new[j]
            if a[2] != b[2]:
                return False
            if (a[1] == "fixed") != (b[1] == "fixed"):
                return False
            i += a[0] <= b[0]
            j += b[0] <= a[0]
        # Newly protected output may already have been evicted.
        old_end = old[-1][0] if old else 0
        start = 0
        for end, kind, _ in new:
            if kind == "fixed" and end > old_end and start < len(snap.tokens):
                return False
            start = end
        return bool(old) == bool(new)

    def forward_limit(self, request):
        if not self.schedule_options or not supports_compression(request):
            return None
        req_id = request.request_id
        if req_id not in self.limits:
            cap = self.schedule_options["capacity"]
            layout = layout_for(request)
            if req_id in self.claimed:
                snap = self.claimed[req_id][1]
                cap_boundary = len(snap.tokens) + cap - snap.retained
                boundary = snap.limit.next_event
                kind = "watermark" if boundary < cap_boundary else "capacity"
            else:
                init_fn = getattr(self, "initial_boundary_fn", None)
                prot = self.protected_length(
                    request, 0 if layout else request.num_prompt_tokens
                )
                boundary = init_fn(layout, prot) if init_fn is not None else cap
                kind = "watermark" if boundary < cap else "capacity"
            self.limits[req_id] = ForwardLimit(boundary, layout, kind)
        return self.limits[req_id]

    def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
        req_id = request.request_id
        if req_id in self.needs_rebuild:
            return None
        if self.forward_limit(request) is not None:
            # Capacity-limited policies reclaim between chunks. v0.34 folds its
            # whole-prompt admission gate into allocate_slots; only the actual
            # forward must fit for these requests.
            kwargs["full_sequence_must_fit"] = False
        allocate = super().allocate_slots
        while (blocks := allocate(request, num_new_tokens, *args, **kwargs)) is None:
            if self.evict_oldest():
                continue
            limit = self.limits.get(req_id)
            if limit is None:
                break
            # The native pool actually refused the forward. Concurrent requests
            # can cause this before the per-session hard capacity is reached.
            if req_id in self.claimed:
                key, snap = self.claimed[req_id]
                retained = self.reclaim_snapshot(
                    snap,
                    "pool_pressure",
                    num_new_tokens,
                    session_id=_session_id(key),
                    req_id=req_id,
                )
                succeeded = retained is not None
                if succeeded:
                    cap_boundary = (
                        len(snap.tokens)
                        + self.schedule_options["capacity"]
                        - retained
                    )
                    limit.update(snap.limit.next_event, cap_boundary)
                    self.num_evicted_tokens[req_id] = len(snap.tokens) - retained
            elif req_id in self.active:
                succeeded = not self.compact_active(
                    [req_id],
                    {req_id: request},
                    {req_id: ("pool_pressure", num_new_tokens)},
                )
            else:
                break
            if not succeeded:
                # A failed move may have written some layers. Only a fresh
                # prefill after native preemption/failed admission may use them.
                self.needs_rebuild.add(req_id)
                break
            blocks = allocate(request, num_new_tokens, *args, **kwargs)
            break
        return blocks

    def after_schedule(self, output, requests):
        for new in output.scheduled_new_reqs:
            req = requests[new.req_id]
            if not supports_compression(req):
                continue
            claimed = self.claimed.pop(new.req_id, None)
            protected = (
                0
                if self.schedule_options and layout_for(req)
                else req.num_prompt_tokens
            )
            key = session_key(req)
            previous = self.idle.get(key)
            if (
                previous
                and req.prompt_token_ids[: previous.protected]
                == previous.tokens[: previous.protected]
            ):
                # A template rewrite can invalidate generated KV while leaving
                # the original system and task boundary intact.
                protected = previous.protected
            protected = self.protected_length(req, protected)
            handle = None
            reused = 0
            resident_before = 0
            if claimed is not None:
                _, snap = claimed
                protected, handle = snap.protected, snap.handle
                reused = len(snap.tokens)
                resident_before = snap.retained
                logger.info(
                    "KV session resumed %s: logical=%d resident=%d suffix=%d",
                    new.req_id,
                    reused,
                    resident_before,
                    req.num_prompt_tokens - reused,
                )
            cause = (
                "resume"
                if claimed
                else "prefix_miss"
                if previous
                else "cold_or_branch"
            )
            limit = self.forward_limit(req)
            prompt = (
                (limit.layout, req.num_prompt_tokens, cause)
                if limit is not None
                else None
            )
            markers = request_markers(req.sampling_params.extra_args)
            args = (
                new.req_id,
                protected,
                req.num_prompt_tokens,
                handle,
                prompt,
                markers,
            )
            cold_limit = require_uniform(
                self.rpc(worker.start_session, args=args),
                "start_session",
            )
            if handle is None and limit is not None and cold_limit is not None:
                limit.update(cold_limit, self.schedule_options["capacity"])
            self.active[new.req_id] = (key, protected)
            miss = self.prefix_misses.pop(new.req_id, None)
            start_fields = {
                "req_id": new.req_id,
                "session_id": _session_id(key),
                "dp_rank": self.dp_rank,
                "cause": cause,
                "prompt_tokens": req.num_prompt_tokens,
                "reused_tokens": reused,
                "prefill_tokens": req.num_prompt_tokens - reused,
                "resident_before": resident_before,
                "protected_tokens": protected,
            }
            if miss is not None and claimed is None:
                start_fields["prefix_matched"] = miss[0]
                start_fields["snapshot_logical"] = miss[1]
            self.event_log.emit("start", **start_fields)
        # Admission can fail after the prefix lookup, e.g. due to token or
        # page limits. Return its exclusive claim for retry or pressure eviction.
        for req_id, (key, snap) in self.claimed.items():
            for manager in self.managers:
                manager.req_to_blocks.pop(req_id)
                manager.num_cached_block.pop(req_id, None)
            self.num_evicted_tokens.pop(req_id)
            if req_id in self.needs_rebuild:
                self.needs_rebuild.remove(req_id)
                self.discard(
                    snap, reason="rebuild_failed", session_id=_session_id(key)
                )
            else:
                self.idle[key] = snap
            self.limits.pop(req_id, None)
        self.claimed.clear()

    def compression_tables(self, req_id, seen):
        tables = {}
        resident = seen - self.num_evicted_tokens.get(req_id, 0)
        for gid, size in self.full_groups.items():
            group = self.managers[gid].req_to_blocks[req_id]
            if resident > len(group) * size or any(
                b.is_null or b.ref_cnt != 1 for b in group
            ):
                raise RuntimeError(
                    "compression requires an exclusive, complete page table"
                )
            tables[gid] = [b.block_id for b in group]
        return tables

    def release_tail(self, blocks, retained):
        freed = 0
        for gid, size in self.full_groups.items():
            used = (retained + size - 1) // size
            group = blocks[gid]
            tail = group[used:]
            del group[used:]
            self.block_pool.free_blocks(reversed(tail))
            freed += len(tail)
        return freed

    def reclaim_snapshot(
        self, snap, reason, reserve, *, session_id: str | None = None, req_id=None
    ):
        seen = len(snap.tokens)
        before = snap.retained
        tables = {g: [b.block_id for b in snap.blocks[g]] for g in self.full_groups}
        counts = [len(group) for group in snap.blocks]
        rank_results = self.rpc(
            worker.reclaim_parked,
            args=(snap.handle, seen, tables, counts, reason, reserve),
        )
        if not rank_results or any(result is None for result in rank_results):
            return None
        decisions = [(r[0], r[1]) for r in rank_results]
        if any(decision != decisions[0] for decision in decisions[1:]):
            logger.error("TP workers diverged in reclaim_parked: %r", decisions)
            return None
        retained, next_event = decisions[0]
        metrics = aggregate_rank_metrics([r[2] for r in rank_results])
        self.release_tail(snap.blocks, retained)
        snap.retained = retained
        if next_event is not None and snap.limit is not None:
            cap_boundary = seen + self.schedule_options["capacity"] - retained
            snap.limit.update(next_event, cap_boundary)
        self.event_log.emit(
            "compact",
            req_id=req_id,
            session_id=session_id,
            dp_rank=self.dp_rank,
            reason=reason,
            logical_tokens=seen,
            resident_before=before,
            resident_after=retained,
            **metrics,
        )
        return retained

    def compact_active(self, req_ids, requests, events=None):
        work = {}
        for req_id in req_ids:
            if req_id in self.active and req_id in requests:
                seen = requests[req_id].num_computed_tokens
                work[req_id] = (seen, self.compression_tables(req_id, seen))
                if events and req_id in events:
                    work[req_id] += events[req_id]
        if not work:
            return []
        rank_results = self.rpc(worker.compact_active, args=(work,))
        failed = []
        for req_id, args in work.items():
            seen = args[0]
            before = seen - self.num_evicted_tokens.get(req_id, 0)
            per_rank = [results[req_id] for results in rank_results]
            if not per_rank or any(item is None for item in per_rank):
                failed.append(req_id)
                continue
            decisions = [(item[0], item[1]) for item in per_rank]
            if any(decision != decisions[0] for decision in decisions[1:]):
                logger.error(
                    "TP workers diverged in compact_active for %s: %r",
                    req_id,
                    decisions,
                )
                failed.append(req_id)
                continue
            retained, limit = decisions[0]
            metrics = aggregate_rank_metrics([item[2] for item in per_rank])
            if limit is not None:
                cap_boundary = (
                    seen + self.schedule_options["capacity"] - retained
                    if self.schedule_options
                    else limit
                )
                self.limits[req_id].update(limit, cap_boundary)
            blocks = [m.req_to_blocks[req_id] for m in self.managers]
            freed = self.release_tail(blocks, retained)
            logger.info(
                "KV event %s: logical=%d retained=%d freed_pages=%d",
                req_id,
                seen,
                retained,
                freed,
            )
            self.num_evicted_tokens[req_id] = seen - retained
            key, _ = self.active[req_id]
            reason = events[req_id][0] if events and req_id in events else "action"
            self.event_log.emit(
                "compact",
                req_id=req_id,
                session_id=_session_id(key),
                dp_rank=self.dp_rank,
                reason=reason,
                logical_tokens=seen,
                resident_before=before,
                resident_after=retained,
                **metrics,
            )
        return failed

    def finish(self, request):
        req_id = request.request_id
        active = self.active.get(req_id)
        if active is None:
            return
        key, protected = active
        seen = request.num_computed_tokens
        if (
            key is None
            or seen < request.num_prompt_tokens
            or request.status
            not in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            )
        ):
            before = max(0, seen - self.num_evicted_tokens.get(req_id, 0))
            rank_metrics = [
                m
                for m in self.rpc(worker.discard_active, args=(req_id, seen))
                if m is not None
            ]
            metrics = aggregate_rank_metrics(rank_metrics) if rank_metrics else {}
            del self.active[req_id]
            self.event_log.emit(
                "turn_end",
                req_id=req_id,
                session_id=_session_id(key),
                dp_rank=self.dp_rank,
                status="discarded",
                finish_status=request.status.name,
                prompt_tokens=request.num_prompt_tokens,
                output_tokens=request.num_output_tokens,
                logical_tokens=seen,
                resident_before=before,
                resident_after=0,
                protected_tokens=protected,
                **metrics,
            )
            return
        blocks = [manager.req_to_blocks[req_id] for manager in self.managers]
        tables = self.compression_tables(req_id, seen)
        handle = next(self.handles)
        rank_results = self.rpc(
            worker.park_session, args=(req_id, handle, seen, tables)
        )
        invalid = not rank_results or any(result is None for result in rank_results)
        if not invalid:
            decisions = [(r[0], r[1], r[3]) for r in rank_results]
            if any(decision != decisions[0] for decision in decisions[1:]):
                logger.error(
                    "TP workers diverged in park_session for %s: %r",
                    req_id,
                    decisions,
                )
                invalid = True
        if invalid:
            if any(result is not None for result in rank_results):
                self.rpc(worker.discard_parked, args=(handle,))
            del self.active[req_id]
            self.event_log.emit(
                "turn_end",
                req_id=req_id,
                session_id=_session_id(key),
                dp_rank=self.dp_rank,
                status="park_failed",
                finish_status=request.status.name,
                prompt_tokens=request.num_prompt_tokens,
                output_tokens=request.num_output_tokens,
                logical_tokens=seen,
                protected_tokens=protected,
            )
            return
        before, retained, stats, next_event, _ = rank_results[0]
        metrics = aggregate_rank_metrics([r[4] for r in rank_results])
        freed = self.release_tail(blocks, retained)
        limit = self.limits.get(req_id)
        if limit and next_event is not None:
            cap_boundary = (
                seen + self.schedule_options["capacity"] - retained
                if self.schedule_options
                else next_event
            )
            limit.update(next_event, cap_boundary)
        # Transfer ownership out of the completed request before native free().
        # Recurrent pages follow the session intact, including their logical layout.
        for manager in self.managers:
            del manager.req_to_blocks[req_id]
        while self.idle.count_for_key(key) >= MAX_BRANCHES_PER_SESSION:
            oldest = self.idle.pop_oldest_for_key(key)
            if oldest is not None:
                self.discard(oldest, reason="replace", session_id=_session_id(key))
        while len(self.idle) >= self.max_idle:
            self.evict_oldest("max_idle")
        self.idle[key] = Snapshot(
            handle,
            request.all_token_ids[:seen],
            protected,
            retained,
            blocks,
            limit,
        )
        del self.active[req_id]
        logger.info(
            "KV session parked %s: logical=%d resident=%d->%d freed_pages=%d %s",
            req_id,
            seen,
            before,
            retained,
            freed,
            stats,
        )
        self.event_log.emit(
            "turn_end",
            req_id=req_id,
            session_id=_session_id(key),
            dp_rank=self.dp_rank,
            status="parked",
            finish_status=request.status.name,
            prompt_tokens=request.num_prompt_tokens,
            output_tokens=request.num_output_tokens,
            logical_tokens=seen,
            resident_before=before,
            resident_after=retained,
            protected_tokens=protected,
            **metrics,
        )

    def reset_active(self, request):
        self.needs_rebuild.discard(request.request_id)
        if active := self.active.get(request.request_id):
            # Native preemption replays the full logical transcript. Discard
            # the old score coordinates and retain the original prompt boundary.
            self.limits.pop(request.request_id, None)
            key, protected = active
            prompt = (
                (layout_for(request), request.num_prompt_tokens, "preemption")
                if self.schedule_options
                else None
            )
            markers = request_markers(request.sampling_params.extra_args)
            args = (
                request.request_id,
                protected,
                request.num_tokens,
                None,
                prompt,
                markers,
            )
            self.rpc(worker.start_session, args=args)
            logger.info("KV session preemption rebuild for %s", request.request_id)
            self.event_log.emit(
                "preemption",
                req_id=request.request_id,
                session_id=_session_id(key),
                dp_rank=self.dp_rank,
                logical_tokens=request.num_computed_tokens,
            )

    def free(self, request: Request) -> None:
        super().free(request)
        self.needs_rebuild.discard(request.request_id)
        self.limits.pop(request.request_id, None)
        self.num_evicted_tokens.pop(request.request_id, None)
        self.prefix_misses.pop(request.request_id, None)


class CompressionScheduler(Scheduler):
    kv_cache_manager_cls = SessionCacheManager
    kv_cache_manager: SessionCacheManager

    def bind_worker_rpc(self, rpc):
        config = compression_config(self.vllm_config)
        if config is None:
            raise ValueError("CompressionScheduler requires a kv_compression config")
        self.kv_cache_manager.bind(
            rpc,
            config,
            dp_rank=self.parallel_config.data_parallel_rank,
            dp_size=self.parallel_config.data_parallel_size,
        )

    @staticmethod
    def validate_config(config, compression):
        from vllm.platforms import current_platform

        if not isinstance(compression.get("policy"), str):
            raise ValueError("kv_compression requires a policy class path")
        unknown = set(compression) - {
            "policy",
            "options",
            "max_idle_sessions",
            "protected_tokens",
            "event_log",
        }
        if unknown:
            raise ValueError(f"unknown kv_compression options: {sorted(unknown)}")
        resolve_event_log_path(compression)
        parallel = config.parallel_config
        if (
            not current_platform.is_cuda()
            or parallel.pipeline_parallel_size != 1
            or getattr(parallel, "decode_context_parallel_size", 1) != 1
            or getattr(parallel, "prefill_context_parallel_size", 1) != 1
            or bool(getattr(parallel, "enable_batch_sharded_sampling", False))
            or parallel.use_ubatching
            or config.scheduler_config.async_scheduling
            or config.cache_config.enable_prefix_caching
            or config.cache_config.enable_extensible_kv_cache
            or config.cache_config.kv_offloading_size
            or not config.model_config.enforce_eager
            or config.speculative_config
            or config.kv_transfer_config
            or config.ec_transfer_config
            or config.model_config.is_encoder_decoder
            or config.aux_output_config.enabled
            or config.model_config.runner_type != "generate"
            or config.model_config.is_diffusion
        ):
            raise ValueError(
                "kv_compression requires CUDA generation with PP=1, "
                "--enforce-eager --no-async-scheduling --no-enable-prefix-caching "
                "--no-enable-extensible-kv-cache and CompressionScheduler. "
                "Pipeline/context parallelism, batch-sharded sampling, speculation, "
                "microbatching, routed expert capture, diffusion, KV offloading "
                "and cache transfer are unsupported."
            )

    def _limit_forward(self, request, start, tokens):
        limit = self.kv_cache_manager.forward_limit(request)
        return limit.boundary(start, tokens) if limit else tokens

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills=throttle_prefills)
        self.kv_cache_manager.after_schedule(output, self.requests)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        failures = []
        cache = self.kv_cache_manager
        capacity_events = {}
        for req_id in scheduler_output.num_scheduled_tokens:
            limit = cache.limits.get(req_id)
            if limit and req_id in self.requests:
                reason = limit.reason(self.requests[req_id].num_computed_tokens)
                if reason:
                    capacity_events[req_id] = (reason, 0)
        if req_ids := model_runner_output.kv_compression_req_ids:
            # Apply sampled decisions before native stop handling can park a snapshot.
            failed = cache.compact_active(req_ids, self.requests)
            if failed:
                failures = self.finish_requests(failed, RequestStatus.FINISHED_ERROR)
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if capacity_events:
            # EOS/length-capped turns have already parked with their ordinary
            # turn-end budget. Only a continuing request needs another slot.
            failed = cache.compact_active(
                capacity_events, self.requests, capacity_events
            )
            if failed:
                failures.extend(
                    self.finish_requests(failed, RequestStatus.FINISHED_ERROR)
                )
        exhausted = [
            req_id
            for req_id in capacity_events
            if req_id in self.requests
            and req_id in cache.limits
            and cache.limits[req_id].next_event
            <= self.requests[req_id].num_computed_tokens
        ]
        if exhausted:
            logger.warning("KV capacity exhausted for %s", exhausted)
            failures.extend(
                self.finish_requests(exhausted, RequestStatus.FINISHED_ERROR)
            )
        for request in failures:
            req_id, client = request.request_id, request.client_index
            if client not in outputs:
                outputs[client] = EngineCoreOutputs()
            outputs[client].outputs.append(
                EngineCoreOutput(
                    request_id=req_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    stop_reason="kv_capacity" if req_id in exhausted else None,
                )
            )
        return outputs

    def _free_blocks(self, request):
        self.kv_cache_manager.finish(request)
        super()._free_blocks(request)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        self.kv_cache_manager.reset_active(request)
        super()._preempt_request(request, timestamp, drop_stale_output)

    def reset_prefix_cache(self, *args, **kwargs):
        while self.kv_cache_manager.evict_oldest("reset"):
            pass
        return super().reset_prefix_cache(*args, **kwargs)
