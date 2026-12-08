# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Own the GPU runner's resident addressing, observations, and page writes.

The runner keeps logical token positions for RoPE, sampling and recurrent
states. Only full-attention slot mappings and visible KV lengths use resident
coordinates. This adapter is the only compression module that knows the GPU
runner's request-state slots and block-table representation.
"""

import logging
from dataclasses import dataclass, field
from functools import partial

import torch

from .pages import compact_layer, kernel_pages, validate_keep
from .policy import KVCompressionPolicy, PagedQuery, PagedQueryBatch

logger = logging.getLogger(__name__)


def paged_cache_view(cache: torch.Tensor) -> torch.Tensor:
    """Expose native FA [pages, heads, slots, K+V] as [2,pages,slots,heads,dim].

    This is a strided view, so observations and compaction share the native
    allocation and write back to the storage subsequently read by attention.
    """
    if cache.ndim != 4 or cache.shape[-1] % 2:
        raise ValueError("expected native FlashAttention [pages, heads, slots, K+V]")
    return cache.unflatten(-1, (2, cache.shape[-1] // 2)).permute(3, 0, 2, 1, 4)


def resident_slot_mappings(batch, tables, full_groups, offsets, out):
    """Address full-attention KV without applying evictions to RoPE positions.

    Recurrent groups do not use token slot mappings; their PAD slots and state
    tables are retained. Padding is masked before indexing any physical page.
    """
    # Match the native kernel's full-capacity padding: a smaller batch must
    # never expose slot IDs left by the previous larger batch.
    out.fill_(-1)
    slots = out[:, : batch.num_tokens_after_padding]
    for row in range(batch.num_reqs):
        first = int(batch.query_start_loc_np[row])
        last = int(batch.query_start_loc_np[row + 1])
        for gid, size in full_groups.items():
            resident = batch.positions[first:last] - offsets[row]
            pages = tables[gid][row].index_select(0, (resident // size).long())
            slots[gid, first:last] = pages.long() * size + resident % size
    return slots


@dataclass
class Session:
    policy: KVCompressionPolicy
    protected: int
    decode_from: int
    evicted: int = 0
    pending_keep: torch.Tensor | None = None
    peak_resident: int = 0
    turn_peak_resident: int = 0
    peak_full_bytes: int = 0
    turn_peak_full_bytes: int = 0
    peak_recurrent_bytes: int = 0
    peak_total_bytes: int = 0
    released_pages: int = 0
    # Lossless per-turn physical KV transition points:
    # [logical_tokens, resident_tokens, full_bytes, recurrent_bytes].
    turn_trace: list[list[int]] = field(default_factory=list)
    trace_last: tuple[int, int, int] | None = None


class CompressionRunner:
    def __init__(self, runner, config):
        from vllm.tokenizers import cached_tokenizer_from_config
        from vllm.utils.import_utils import resolve_obj_by_qualname
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

        self.runner = runner
        self.policy_cls = resolve_obj_by_qualname(config["policy"])
        if not issubclass(self.policy_cls, KVCompressionPolicy):
            raise ValueError("policy must implement KVCompressionPolicy")
        self.options = config.get("options", {})
        self.tokenizer = cached_tokenizer_from_config(runner.model_config)
        self.full_groups: dict[int, int] = {}
        self.layers = []
        self.layer_names: list[str] = []
        self.active: dict[str, Session] = {}
        self.parked: dict[int, Session] = {}
        self.page_sizes = [
            group.kv_cache_spec.page_size_bytes * len(group.layer_names)
            for group in runner.kv_cache_config.kv_cache_groups
        ]
        self.query_rows = []
        self.logit_rows = []
        self.collecting = False
        self.offsets = None
        self.batch = None
        self.logical_ends: dict[str, int] = {}
        for gid, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            if isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "none":
                continue
            if (
                type(spec) is not FullAttentionSpec
                or spec.sliding_window is not None
                or spec.attention_chunk_size is not None
                or spec.non_causal
                or spec.tokens_per_state != 1
                or spec.head_size_v != spec.head_size
            ):
                raise ValueError(f"unsupported compression cache spec: {spec}")
            self.full_groups[gid] = spec.block_size
            for name in group.layer_names:
                layer = runner.compilation_config.static_forward_context[name]
                impl = layer.impl
                if not (
                    isinstance(impl, FlashAttentionImpl)
                    and impl.attn_type == AttentionType.DECODER
                    and impl.sliding_window == (-1, -1)
                    and impl.alibi_slopes is None
                    and not impl.logits_soft_cap
                    and impl.sinks is None
                    and impl.kv_sharing_target_layer_name is None
                    and layer.kv_cache.ndim == 4
                    and layer.kv_cache.dtype in (torch.float16, torch.bfloat16)
                    and layer.kv_cache.shape[1] == spec.num_kv_heads
                    and layer.kv_cache.shape[-1] == 2 * spec.head_size
                    and spec.block_size % layer.kv_cache.shape[2] == 0
                ):
                    raise ValueError(
                        f"{name} requires unshared fp16/bf16 full FlashAttention"
                    )
                self.layers.append((gid, layer))
                self.layer_names.append(name)
        if not self.layers:
            raise ValueError(
                "KV compression requires at least one full attention layer"
            )
        # Check server policy options before accepting any requests.
        probe = self.new_policy()
        self.observed_layers = {
            index for index in range(len(self.layers)) if probe.wants_layer(index)
        }

    def new_policy(self):
        policy = self.policy_cls(
            tokenizer=self.tokenizer,
            num_layers=len(self.layers),
            device=self.runner.device,
            **self.options,
        )
        policy.bind_cache_geometry(
            max(self.full_groups.values()), self.runner.model_config.max_model_len
        )
        return policy

    def prepare_batch(self, batch):
        """Build resident slots without changing the runner's logical inputs.

        Batch rows are transient and can be in a different order from the
        persistent request-state slots. Gathered tables use batch rows; page
        counts and subsequent allocator appends use persistent state slots.
        """
        self.batch = batch
        self.logical_ends.clear()
        self.query_rows.clear()
        self.logit_rows.clear()
        offsets = []
        # The synchronous, non-speculative path has exact CPU token counts.
        ids = batch.input_ids[: batch.num_tokens].tolist()
        for row, req_id in enumerate(batch.req_ids):
            n = int(batch.num_scheduled_tokens[row])
            cursor = int(batch.query_start_loc_np[row])
            start = int(batch.num_computed_tokens_np[row])
            self.logical_ends[req_id] = start + n
            state = self.active.get(req_id)
            offsets.append(state.evicted if state else 0)
            if state is not None:
                resident = start + n - state.evicted
                state.peak_resident = max(state.peak_resident, resident)
                state.turn_peak_resident = max(state.turn_peak_resident, resident)
                if getattr(self, "page_sizes", None):
                    allocation = [
                        count * size
                        for count, size in zip(
                            self.page_counts(req_id), self.page_sizes
                        )
                    ]
                    full_bytes = sum(allocation[g] for g in self.full_groups)
                    recurrent_bytes = sum(allocation) - full_bytes
                    state.peak_full_bytes = max(state.peak_full_bytes, full_bytes)
                    state.turn_peak_full_bytes = max(
                        state.turn_peak_full_bytes, full_bytes
                    )
                    state.peak_recurrent_bytes = max(
                        state.peak_recurrent_bytes, recurrent_bytes
                    )
                    state.peak_total_bytes = max(
                        state.peak_total_bytes, full_bytes + recurrent_bytes
                    )
                    trace_key = (full_bytes, recurrent_bytes, state.evicted)
                    if trace_key != state.trace_last:
                        state.turn_trace.append(
                            [start + n, resident, full_bytes, recurrent_bytes]
                        )
                        state.trace_last = trace_key
                if state.policy.tracks_forward:
                    state.policy.append(
                        start,
                        ids[cursor : cursor + n],
                        state.protected,
                        start >= state.decode_from,
                    )
                if start >= state.decode_from:
                    assert n == 1  # synchronous decoding without speculation
                    if state.policy.wants_query(ids[cursor]):
                        self.query_rows.append(
                            (state, row, cursor, start + 1 - state.evicted)
                        )
                if state.policy.needs_logits and start + n >= int(
                    batch.prefill_len_np[row]
                ):
                    self.logit_rows.append((state, row))

        collecting = bool(self.query_rows)
        if len(self.query_rows) > 1:
            _, rows, tokens, lengths = zip(*self.query_rows)
            # Request rows select page tables; packed token offsets select Q/LSE.
            # Transfer these indices once for all layers of this forward.
            self.batch_indices = torch.tensor(
                (rows, tokens, lengths),
                dtype=torch.int32,
                device=batch.positions.device,
            )
        if collecting != self.collecting:
            observed = getattr(self, "observed_layers", None)
            for index, (_, layer) in enumerate(self.layers):
                active = collecting and (observed is None or index in observed)
                layer.impl.kv_query_observer = (
                    partial(self.observe, index) if active else None
                )
            self.collecting = collecting

        self.offsets_cpu = torch.tensor(offsets, dtype=torch.int32)
        self.offsets = self.offsets_cpu.to(batch.positions.device)
        native = self.runner.block_tables
        tables = native.gather_block_tables(
            batch.idx_mapping,
            num_reqs_padded=batch.num_reqs_after_padding,
            num_computed_tokens=self.runner.req_states.num_computed_tokens.gpu,
        )
        # Do not run native logical slot addressing first: after compaction a
        # logical block index can exceed the resident table's physical width.
        slots = resident_slot_mappings(
            batch, tables, self.full_groups, offsets, native.slot_mappings
        )
        return tables, slots

    def adjust_attn_metadata(self, metadata):
        """Correct only full-attention visibility; recurrent metadata stays logical."""
        from vllm import envs

        batch = self.batch
        if batch is None:
            return
        updated = set()
        for name in self.layer_names:
            item = metadata[name]
            if id(item) in updated:
                continue
            updated.add(id(item))
            item.seq_lens = item.seq_lens - self.offsets
            if not envs.VLLM_BATCH_INVARIANT:
                item.max_seq_len = max(
                    self.logical_ends[req_id] - int(self.offsets_cpu[row])
                    for row, req_id in enumerate(batch.req_ids)
                )
            # Native AOT scheduling was computed before resident lengths were
            # installed. Let FA compute a matching schedule for this forward.
            item.scheduler_metadata = None

    def page_counts(self, req_id):
        """Allocator page counts, indexed by persistent request-state slots."""
        index = self.runner.req_states.req_id_to_index[req_id]
        return self.runner.block_tables.num_blocks.np[:, index].tolist()

    def observe(self, index, query, cache, block_table, lse, scale):
        cache = paged_cache_view(cache)
        size = cache.shape[2]
        if len(self.query_rows) > 1:
            rows, tokens, seq_used = self.batch_indices.unbind()
            states, _, _, lengths = zip(*self.query_rows)
            num_pages = (max(lengths) + size - 1) // size
            batch = PagedQueryBatch(
                query.index_select(0, tokens),
                cache,
                block_table[:, :num_pages].index_select(0, rows),
                lengths,
                seq_used,
                lse.T.index_select(0, tokens),
                scale,
            )
            self.policy_cls.observe_batch(
                index, [state.policy for state in states], batch
            )
            return
        for state, row, token, length in self.query_rows:
            pages = block_table[row, : (length + size - 1) // size]
            state.policy.observe(
                index,
                PagedQuery(query[token], cache, pages, length, lse[:, token], scale),
            )

    def after_forward(self, logits):
        for state, *_ in self.query_rows:
            state.policy.end_query()
        for state, row in self.logit_rows:
            state.policy.record_logits(logits[row])
        self.query_rows.clear()
        self.logit_rows.clear()

    def after_sample(self, output):
        compact_ids = []
        for row, tokens in enumerate(output.sampled_token_ids):
            req_id = output.req_ids[row]
            state = self.active.get(req_id)
            if state is None or not tokens:
                continue
            (token,) = tokens  # synchronous generation without speculation
            # A sample does not have KV yet. Batch end counts only the tokens
            # included in this forward, independently of sampler bookkeeping.
            length = self.logical_ends[req_id] - state.evicted
            state.pending_keep = state.policy.on_sample(token, length, state.protected)
            if state.pending_keep is not None:
                compact_ids.append(req_id)
        return compact_ids or None

    def finish_output(self, async_output):
        """Resolve synchronous samples before the scheduler can free their pages."""
        output = async_output.get_output()
        output.kv_compression_req_ids = self.after_sample(output)
        return output

    def compact(self, state: Session, length: int, tables: dict[int, list[int]], keep):
        if keep is None:
            return length
        validate_keep(
            keep,
            len(self.layers),
            length,
            state.protected,
            self.layers[0][1].kv_cache.device,
        )
        page_tables: dict[tuple[int, int], torch.Tensor] = {}
        for indices, (gid, layer) in zip(keep, self.layers):
            cache = paged_cache_view(layer.kv_cache)
            # Allocator pages remain the ownership/release unit; each native
            # attention layer can expose smaller virtual kernel pages.
            geometry = gid, cache.shape[2]
            if geometry not in page_tables:
                page_tables[geometry] = kernel_pages(
                    tables[gid], self.full_groups[gid], cache
                )
            compact_layer(cache, page_tables[geometry], indices, state.protected)
        state.policy.apply_keep(keep)
        return keep.shape[1]

    @staticmethod
    def _policy_event_summary(state: Session) -> dict:
        raw = state.policy.stats()
        if not raw:
            return {}
        events = raw.get("events")
        if isinstance(events, list):
            summary = {
                k: v for k, v in raw.items() if k not in ("events", "session_starts")
            }
            summary["event_count"] = len(events)
            if events:
                summary["last_event"] = dict(events[-1])
            return summary
        return dict(raw)

    def _allocation_metrics(
        self, state: Session, counts: list[int], before: int, retained: int
    ) -> tuple[list[int], int, dict]:
        after = counts.copy()
        for gid, size in self.full_groups.items():
            after[gid] = (retained + size - 1) // size
        freed = sum(counts) - sum(after)
        sizes = getattr(self, "page_sizes", ())
        full = sum(
            n * s
            for i, (n, s) in enumerate(zip(counts, sizes))
            if i in self.full_groups
        )
        full_after = sum(
            n * s for i, (n, s) in enumerate(zip(after, sizes)) if i in self.full_groups
        )
        recurrent = sum(n * s for n, s in zip(counts, sizes)) - full
        turn_peak_resident = max(state.turn_peak_resident, before)
        state.turn_peak_resident = turn_peak_resident
        state.peak_resident = max(state.peak_resident, turn_peak_resident)
        turn_peak_full_bytes = max(state.turn_peak_full_bytes, full)
        state.turn_peak_full_bytes = turn_peak_full_bytes
        state.peak_full_bytes = max(state.peak_full_bytes, turn_peak_full_bytes)
        state.peak_recurrent_bytes = max(state.peak_recurrent_bytes, recurrent)
        state.peak_total_bytes = max(state.peak_total_bytes, full + recurrent)
        metrics = {
            "occupied_pages": list(counts),
            "occupied_pages_after": after,
            "freed_pages": freed,
            "released_pages": state.released_pages,
            "full_bytes": full,
            "full_bytes_after": full_after,
            "recurrent_bytes": recurrent,
            "turn_peak_resident": turn_peak_resident,
            "peak_resident": state.peak_resident,
            "turn_peak_full_bytes": turn_peak_full_bytes,
            "peak_full_bytes": state.peak_full_bytes,
            "peak_recurrent_bytes": state.peak_recurrent_bytes,
            "peak_total_bytes": state.peak_total_bytes,
        }
        return after, freed, metrics

    def compact_event(self, state, seen, tables, counts, keep):
        """Record allocator pages before/after the same policy event on any path."""
        before = seen - state.evicted
        with state.policy.timed("move_seconds"):
            retained = self.compact(state, before, tables, keep)
        _, freed, metrics = self._allocation_metrics(state, counts, before, retained)
        state.released_pages += freed
        metrics["released_pages"] = state.released_pages
        state.policy.record_compaction(
            occupied_pages=counts,
            full_bytes=metrics["full_bytes"],
            full_bytes_after=metrics["full_bytes_after"],
            recurrent_bytes=metrics["recurrent_bytes"],
            freed_pages=freed,
            peak_full_bytes=metrics["turn_peak_full_bytes"],
        )
        metrics["policy"] = self._policy_event_summary(state)
        return retained, metrics

    def compact_active(self, requests):
        retained_by_id = {}
        for req_id, work in requests.items():
            seen, tables, *event = work
            state = self.active[req_id]
            try:
                length = seen - state.evicted
                counts = self.page_counts(req_id)
                if event:
                    reason, reserve = event
                    keep = state.policy.select_event(reason, reserve=reserve)
                    retained, metrics = self.compact_event(
                        state, seen, tables, counts, keep
                    )
                    next_boundary = state.policy.next_boundary()
                else:
                    assert state.pending_keep is not None
                    retained = self.compact(state, length, tables, state.pending_keep)
                    _, freed, metrics = self._allocation_metrics(
                        state, counts, length, retained
                    )
                    state.released_pages += freed
                    metrics["released_pages"] = state.released_pages
                    metrics["policy"] = self._policy_event_summary(state)
                    next_boundary = None
                index = self.runner.req_states.req_id_to_index[req_id]
                for gid, size in self.full_groups.items():
                    used = (retained + size - 1) // size
                    # Native allocation appends at this CPU count on the next
                    # step; stale table entries beyond it are never gathered.
                    self.runner.block_tables.num_blocks.np[gid, index] = used
                state.evicted = seen - retained
                retained_by_id[req_id] = (retained, next_boundary, metrics)
            except Exception:
                logger.exception("Failed to compact active request %s", req_id)
                retained_by_id[req_id] = None
            finally:
                state.pending_keep = None
        # No pages may change ownership until all copies (including partial
        # writes from a failed request) have completed.
        torch.cuda.synchronize(self.runner.device)
        return retained_by_id

    def park(self, req_id, handle, seen, tables):
        state = self.active[req_id]
        length = seen - state.evicted
        result = None
        try:
            keep = state.policy.finish_turn(length, state.protected)
            counts = self.page_counts(req_id)
            retained, metrics = self.compact_event(state, seen, tables, counts, keep)
            metrics["kv_trace"] = state.turn_trace
            state.turn_trace = []
            state.trace_last = None
            state.turn_peak_resident = retained
            state.turn_peak_full_bytes = metrics["full_bytes_after"]
            stats = dict(state.policy.stats())
            if "events" in stats:
                stats["events"] = len(stats["events"])
                stats.pop("session_starts", None)
            result = (length, retained, stats, state.policy.next_boundary(), metrics)
        except Exception:
            # A copy can fail after some layers have moved. Retire this session
            # and let the scheduler finish the request through its native free().
            logger.exception(
                "Discarding KV session after failed compression for %s", req_id
            )
        # The scheduler can give the released pages to another request as soon
        # as this RPC returns. All model writes and relocations must be visible.
        torch.cuda.synchronize(self.runner.device)
        del self.active[req_id]
        if result is not None:
            state.evicted = seen - retained
            self.parked[handle] = state
        return result


# Module-level functions are serialized by Executor.collective_rpc. Tensor
# data and policy instances stay on the worker side for their entire lifetime.
def initialize_worker(worker, config):
    adapter = CompressionRunner(worker.model_runner, config)
    worker.model_runner.kv_compression = adapter
    schedule = adapter.new_policy().scheduling()
    if schedule is not None:
        return adapter.full_groups, schedule
    return adapter.full_groups


@torch.inference_mode()
def start_session(
    worker, req_id, protected, decode_from, handle=None, prompt=None, markers=None
):
    adapter = worker.model_runner.kv_compression
    if handle is None:
        state = Session(adapter.new_policy(), protected, decode_from)
        if markers is not None:
            state.policy.configure_markers(markers)
    else:
        state = adapter.parked.pop(handle)
        state.decode_from = decode_from
    if prompt is not None:
        layout, prompt_end, cause = prompt
        state.policy.start_prompt(layout, prompt_end, handle is not None, cause)
    adapter.active[req_id] = state
    return state.policy.cold_boundary(protected) if handle is None else None


@torch.inference_mode()
def compact_active(worker, requests):
    return worker.model_runner.kv_compression.compact_active(requests)


@torch.inference_mode()
def park_session(worker, req_id, handle, seen, tables):
    return worker.model_runner.kv_compression.park(
        req_id, handle, seen, tables
    )


@torch.inference_mode()
def reclaim_parked(worker, handle, seen, tables, counts, reason, reserve):
    """An exact continuation needs space before its parked pages can be claimed."""
    adapter = worker.model_runner.kv_compression
    state = adapter.parked[handle]
    try:
        keep = state.policy.select_event(reason, reserve=reserve)
        retained, metrics = adapter.compact_event(state, seen, tables, counts, keep)
        state.evicted = seen - retained
        state.turn_peak_resident = retained
        state.turn_peak_full_bytes = metrics["full_bytes_after"]
        return retained, state.policy.next_boundary(), metrics
    except Exception:
        logger.exception("Failed to compact parked KV session %s", handle)
        return None
    finally:
        torch.cuda.synchronize(adapter.runner.device)


def discard_active(worker, req_id, seen=None):
    adapter = worker.model_runner.kv_compression
    state = adapter.active.pop(req_id, None)
    if state is None:
        return None
    resident = (
        max(0, seen - state.evicted) if seen is not None else state.turn_peak_resident
    )
    req_to_index = getattr(
        getattr(adapter.runner, "req_states", None), "req_id_to_index", None
    )
    if req_to_index is not None and req_id in req_to_index:
        counts = adapter.page_counts(req_id)
        _, _, metrics = adapter._allocation_metrics(state, counts, resident, resident)
        metrics["full_bytes_after"] = 0
        metrics["occupied_pages_after"] = [0] * len(counts)
    else:
        turn_peak_resident = max(state.turn_peak_resident, resident)
        state.peak_resident = max(state.peak_resident, turn_peak_resident)
        metrics = {
            "freed_pages": 0,
            "released_pages": state.released_pages,
            "turn_peak_resident": turn_peak_resident,
            "peak_resident": state.peak_resident,
            "turn_peak_full_bytes": state.turn_peak_full_bytes,
            "peak_full_bytes": state.peak_full_bytes,
            "peak_recurrent_bytes": state.peak_recurrent_bytes,
            "peak_total_bytes": state.peak_total_bytes,
        }
    metrics["kv_trace"] = state.turn_trace
    metrics["policy"] = adapter._policy_event_summary(state)
    return metrics


def discard_parked(worker, handle):
    worker.model_runner.kv_compression.parked.pop(handle, None)
