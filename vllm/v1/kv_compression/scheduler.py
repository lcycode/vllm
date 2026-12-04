# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exclusive, bounded turn snapshots on vLLM's existing block pool."""

import itertools
from collections import OrderedDict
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
from .schedule import ForwardLimit, layout_for

logger = init_logger(__name__)
SessionKey = tuple[str | None, str] | tuple[str | None, str, MarkerProfile]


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
    identity = extra.get("kv_session")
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

    def bind(self, rpc, config):
        self.max_idle = config.get("max_idle_sessions", 16)
        self.protected_tokens = config.get("protected_tokens")
        if type(self.max_idle) is not int or self.max_idle < 1:
            raise ValueError("max_idle_sessions must be a positive integer")
        if self.protected_tokens is not None and (
            type(self.protected_tokens) is not int or self.protected_tokens < 0
        ):
            raise ValueError("protected_tokens must be a nonnegative integer")
        self.rpc = rpc
        (result,) = rpc(worker.initialize_worker, args=(config,))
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
        self.idle: OrderedDict[SessionKey, Snapshot] = OrderedDict()
        self.claimed: dict[str, tuple[SessionKey, Snapshot]] = {}
        self.active: dict[str, tuple[SessionKey | None, int]] = {}
        self.needs_rebuild: set[str] = set()
        self.handles = itertools.count()

    def discard(self, snapshot):
        for blocks in snapshot.blocks:
            self.block_pool.free_blocks(reversed(blocks))
        self.rpc(worker.discard_parked, args=(snapshot.handle,))

    def evict_oldest(self):
        if not self.idle:
            return False
        _, snapshot = self.idle.popitem(last=False)
        self.discard(snapshot)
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
        if not supports_compression(request):
            return super().get_computed_blocks(request, max_cache_hit_length)
        key = session_key(request)
        snap = self.idle.get(key)
        if snap is None or request.num_preemptions:
            return super().get_computed_blocks(request, max_cache_hit_length)
        seen = len(snap.tokens)
        ids = request.prompt_token_ids
        # A new request needs at least one suffix token to produce fresh logits.
        if (
            ids is None
            or len(ids) <= seen
            or seen > request.get_max_cache_hit_length(max_cache_hit_length)
            or self.protected_length(request, snap.protected) != snap.protected
            or not self.compatible_layout(request, snap)
            or ids[:seen] != snap.tokens
        ):
            shared = next(
                (i for i, (a, b) in enumerate(zip(snap.tokens, ids or ())) if a != b),
                min(seen, len(ids or ())),
            )
            logger.info(
                "KV session prefix miss for request %s: matched=%d snapshot=%d",
                request.request_id,
                shared,
                seen,
            )
            return super().get_computed_blocks(request, max_cache_hit_length)

        if snap.limit is not None and snap.limit.next_event <= seen:
            if snap.limit.options["trigger"] != "turn_end":
                return super().get_computed_blocks(request, max_cache_hit_length)
            # The previous turn could finish exactly at capacity without any
            # pending append. Only this matching suffix now requires headroom.
            if self.reclaim_snapshot(snap, "capacity", 1) is None:
                self.discard(self.idle.pop(key))
                return super().get_computed_blocks(request, max_cache_hit_length)
            if snap.limit.next_event <= seen:
                return super().get_computed_blocks(request, max_cache_hit_length)

        req_id = request.request_id
        del self.idle[key]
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
            config = self.schedule_options
            initial = (
                config["initial"]
                if config["trigger"] == "watermark"
                else config["capacity"]
            )
            early = config["early"]
            if req_id in self.claimed:
                prior = self.claimed[req_id][1].limit
                initial, early = prior.next_event, prior.early
            self.limits[req_id] = ForwardLimit(
                config, initial, early, layout_for(request)
            )
        return self.limits[req_id]

    def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
        req_id = request.request_id
        if req_id in self.needs_rebuild:
            return None
        if self.forward_limit(request) is not None:
            # Progressive policies reclaim between chunks. v0.34 folds its
            # whole-prompt admission gate into allocate_slots; only the actual
            # forward must fit for these requests.
            kwargs["full_sequence_must_fit"] = False
        allocate = super().allocate_slots
        while (blocks := allocate(request, num_new_tokens, *args, **kwargs)) is None:
            if self.evict_oldest():
                continue
            limit = self.limits.get(req_id)
            if limit is None or limit.options["trigger"] != "turn_end":
                break
            # The native pool actually refused the forward. Concurrent requests
            # can cause this before the per-session hard capacity is reached.
            if req_id in self.claimed:
                _, snap = self.claimed[req_id]
                retained = self.reclaim_snapshot(snap, "pool_pressure", num_new_tokens)
                succeeded = retained is not None
                if succeeded:
                    limit.next_event = snap.limit.next_event
                    self.num_evicted_tokens[req_id] = len(snap.tokens) - retained
            elif req_id in self.active:
                succeeded = not self.compact_active(
                    [req_id],
                    {req_id: request},
                    {req_id: ("pool_pressure", None, num_new_tokens)},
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
            if claimed is not None:
                _, snap = claimed
                protected, handle = snap.protected, snap.handle
                logger.info(
                    "KV session resumed %s: logical=%d resident=%d suffix=%d",
                    new.req_id,
                    len(snap.tokens),
                    snap.retained,
                    req.num_prompt_tokens - len(snap.tokens),
                )
            limit = self.forward_limit(req)
            prompt = None
            if limit is not None:
                cause = (
                    "resume"
                    if claimed
                    else "prefix_miss"
                    if previous
                    else "cold_or_branch"
                )
                prompt = (limit.layout, req.num_prompt_tokens, cause)
            markers = request_markers(req.sampling_params.extra_args)
            args = (
                new.req_id,
                protected,
                req.num_prompt_tokens,
                handle,
                prompt,
                markers,
            )
            self.rpc(worker.start_session, args=args)
            self.active[new.req_id] = (key, protected)
        # Admission can fail after the prefix lookup, e.g. due to token or
        # page limits. Return its exclusive claim for retry or pressure eviction.
        for req_id, (key, snap) in self.claimed.items():
            for manager in self.managers:
                manager.req_to_blocks.pop(req_id)
                manager.num_cached_block.pop(req_id, None)
            self.num_evicted_tokens.pop(req_id)
            if req_id in self.needs_rebuild:
                self.needs_rebuild.remove(req_id)
                self.discard(snap)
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

    def reclaim_snapshot(self, snap, reason, reserve):
        seen = len(snap.tokens)
        tables = {g: [b.block_id for b in snap.blocks[g]] for g in self.full_groups}
        counts = [len(group) for group in snap.blocks]
        (result,) = self.rpc(
            worker.reclaim_parked,
            args=(snap.handle, seen, tables, counts, reason, reserve),
        )
        if result is not None:
            retained, next_event, first_eviction = result
            self.release_tail(snap.blocks, retained)
            snap.retained = retained
            if next_event is not None:
                snap.limit.next_event = next_event
            if first_eviction is not None:
                snap.limit.early = False
            return retained
        return None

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
        (results,) = self.rpc(worker.compact_active, args=(work,))
        failed = []
        for req_id, args in work.items():
            seen = args[0]
            retained = results[req_id]
            if retained is None:
                failed.append(req_id)
                continue
            if isinstance(retained, (tuple, list)):
                retained, limit, first = retained
                if limit is not None:
                    self.limits[req_id].next_event = limit
                if first is not None:
                    self.limits[req_id].early = False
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
        return failed

    def finish(self, request):
        req_id = request.request_id
        active = self.active.get(req_id)
        if active is None:
            return
        key, protected = active
        if (
            key is None
            or request.num_computed_tokens < request.num_prompt_tokens
            or request.status
            not in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            )
        ):
            self.rpc(worker.discard_active, args=(req_id,))
            del self.active[req_id]
            return
        seen = request.num_computed_tokens
        blocks = [manager.req_to_blocks[req_id] for manager in self.managers]
        tables = self.compression_tables(req_id, seen)
        handle = next(self.handles)
        last_sample = (
            request.all_token_ids[seen] if request.num_tokens == seen + 1 else None
        )
        (result,) = self.rpc(
            worker.park_session, args=(req_id, handle, seen, tables, last_sample)
        )
        if result is None:
            del self.active[req_id]
            return
        before, retained, stats, next_event, first_eviction = result
        freed = self.release_tail(blocks, retained)
        limit = self.limits.get(req_id)
        if limit:
            if next_event is not None:
                limit.next_event = next_event
            if first_eviction is not None:
                limit.early = False
        # Transfer ownership out of the completed request before native free().
        # Recurrent pages follow the session intact, including their logical layout.
        for manager in self.managers:
            del manager.req_to_blocks[req_id]
        if key in self.idle:
            self.discard(self.idle.pop(key))
        while len(self.idle) >= self.max_idle:
            self.evict_oldest()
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

    def reset_active(self, request):
        self.needs_rebuild.discard(request.request_id)
        if active := self.active.get(request.request_id):
            # Native preemption replays the full logical transcript. Discard
            # the old score coordinates and retain the original prompt boundary.
            self.limits.pop(request.request_id, None)
            _, protected = active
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

    def free(self, request: Request) -> None:
        super().free(request)
        self.needs_rebuild.discard(request.request_id)
        self.limits.pop(request.request_id, None)
        self.num_evicted_tokens.pop(request.request_id, None)


class CompressionScheduler(Scheduler):
    kv_cache_manager_cls = SessionCacheManager
    kv_cache_manager: SessionCacheManager

    def bind_worker_rpc(self, rpc):
        config = compression_config(self.vllm_config)
        if config is None:
            raise ValueError("CompressionScheduler requires a kv_compression config")
        self.kv_cache_manager.bind(rpc, config)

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
        }
        if unknown:
            raise ValueError(f"unknown kv_compression options: {sorted(unknown)}")
        parallel = config.parallel_config
        if (
            not current_platform.is_cuda()
            or parallel.world_size != 1
            or parallel.data_parallel_size != 1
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
                "kv_compression requires single-GPU CUDA generation with "
                "--enforce-eager --no-async-scheduling --no-enable-prefix-caching "
                "--no-enable-extensible-kv-cache and CompressionScheduler. "
                "Speculation, microbatching, routed expert capture, diffusion, "
                "KV offloading and cache transfer are unsupported."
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
        events = {}
        capacity_events = {}
        for req_id in scheduler_output.num_scheduled_tokens:
            limit = cache.limits.get(req_id)
            if limit and req_id in self.requests:
                end = self.requests[req_id].num_computed_tokens
                reason = limit.reason(end)
                if reason:
                    if limit.options["trigger"] == "turn_end":
                        capacity_events[req_id] = (reason, None)
                    else:
                        events[req_id] = (reason, limit.transitions.get(end))
        req_ids = list(model_runner_output.kv_compression_req_ids or []) + list(events)
        if req_ids:
            # Process the boundary before native stop handling can park a snapshot.
            failed = cache.compact_active(req_ids, self.requests, events)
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
            for req_id in (*events, *capacity_events)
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
        while self.kv_cache_manager.evict_oldest():
            pass
        return super().reset_prefix_cache(*args, **kwargs)
