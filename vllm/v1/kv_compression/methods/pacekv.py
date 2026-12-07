# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Session-local PaceKV eviction over a shared set of resident positions."""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager

import torch

from ..action_region import ActionRegionDetector
from ..kernels.lse_attn import action_scores, action_scores_ref
from ..markers import MARKERS_ARG, QWEN_MARKERS, request_markers
from ..policy import KVCompressionPolicy
from ..schedule import ScheduleOptions
from .pacekv_config import pacekv_config
from .pacekv_labels import prompt_layout

KIND_TO_ID: dict[str, int] = {
    "fixed": 0,
    "tool_call": 1,
    "tool_result": 2,
    "user": 3,
    "answer": 4,
    "unknown": 5,
    "reasoning": 6,
}
FIXED_ID = KIND_TO_ID["fixed"]


class PaceKVPolicy(KVCompressionPolicy):
    """Own logical history, step-level attention lift, and turn/watermark budgets.

    Fixed messages and the recent turn/token window survive ordinary turn-end
    compaction; older nonfixed chunks compete for the logarithmic budget B_W(n).
    """

    tracks_forward = True

    def __init__(self, *, tokenizer, num_layers, device, markers=None, **options):
        self.cfg = pacekv_config(options)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.layers = num_layers
        self.active_layers = self.cfg.selected_layers(num_layers)
        self._active_layer_set = frozenset(self.active_layers)
        self.positions: list[tuple[int, str, int]] = []
        self.fixed_count = 0
        self.logical = self.step = self.decoded = self.sampled = 0
        self.step_queries = 0
        self.events = []
        self._pending_event = None
        self.next_event = None
        self.first_eviction = None
        self.kind_ids = torch.empty(0, dtype=torch.int8, device=self.device)
        self.step_ids = torch.empty(0, dtype=torch.int32, device=self.device)
        self.score = torch.empty(0, dtype=torch.float32, device=self.device)
        self.obs_steps = torch.empty(0, dtype=torch.int32, device=self.device)
        self.step_mean = torch.empty(0, dtype=torch.float32, device=self.device)
        self.step_count = torch.empty(0, dtype=torch.int32, device=self.device)
        weights = [0.0] * len(KIND_TO_ID)
        for kind, idx in KIND_TO_ID.items():
            if kind != "fixed":
                weights[idx] = self.cfg.resolved_weights[kind]
        self.weight_lut = torch.tensor(weights, dtype=torch.float32, device=self.device)
        self._work_out = torch.empty(0, dtype=torch.float32, device=self.device)
        self._work_len = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._work_seen = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.configure_markers(self.default_markers(markers))
        self.layout = self.ends = ()
        self.prompt_end = 0
        self.decode_step = 1
        self.layer_peak: torch.Tensor | None = None
        self.observed_layers = 0
        self.timings = Counter()
        self.peak = 0
        self.session_starts = []

    @staticmethod
    def default_markers(markers):
        return (
            QWEN_MARKERS if markers is None else request_markers({MARKERS_ARG: markers})
        )

    @classmethod
    def prompt_labeler(cls, options):
        default = cls.default_markers(options.get("markers"))

        def label(tokenizer, ids, messages, render, extra_args):
            markers = request_markers(extra_args) or default
            return prompt_layout(tokenizer, ids, messages, render, markers)

        return label

    @classmethod
    def initial_forward_boundary(
        cls,
        options: dict,
        block_size: int,
        max_model_len: int,
        layout: list,
        protected_prefix: int = 0,
    ) -> int:
        """Compute the cold-start forward boundary before the first turn chunk runs."""
        cfg = pacekv_config(options)
        capacity = min(cfg.capacity or max_model_len, max_model_len)
        fixed = 0
        cursor = 0
        for end, kind, _ in layout:
            if kind == "fixed":
                fixed += end - cursor
            elif cursor < protected_prefix:
                fixed += min(end, protected_prefix) - cursor
            cursor = end
        if cursor < protected_prefix:
            fixed += protected_prefix - cursor
        delta = cfg.next_watermark_delta(0, 0, block_size, capacity - fixed)
        if delta is not None and fixed + delta < capacity:
            return fixed + delta
        return capacity

    def configure_markers(self, markers) -> None:
        action_start, action_end, think_start, think_end = markers
        self.action = ActionRegionDetector(action_start, action_end)
        self.think = ActionRegionDetector(think_start, think_end)

    def bind_cache_geometry(self, block_size, max_model_len):
        """Use allocator pages, which can contain several attention kernel pages."""
        self.block_size = block_size
        self.cfg.capacity = min(self.cfg.capacity or max_model_len, max_model_len)

    def scheduling(self) -> ScheduleOptions:
        return ScheduleOptions(capacity=self.cfg.capacity)

    def wants_layer(self, layer: int) -> bool:
        return layer in self._active_layer_set

    def start_prompt(self, layout, prompt_end, resume, cause):
        self.layout = layout
        self.ends = [span[0] for span in layout]
        self.prompt_end = prompt_end
        self.decode_step = max((s[2] for s in layout), default=self.step + 1)
        self.decode_step = max(1, self.decode_step)
        self.session_starts.append(
            dict(
                cause=cause,
                reused=self.logical if resume else 0,
                prefill=prompt_end - self.logical,
            )
        )
        self.action.reset()
        self.think.reset()
        self.think.inside = bool(layout and layout[-1][1] == "reasoning")

    def _reserve_buffers(self, n: int) -> None:
        if n > len(self.kind_ids):
            size = max(n, 16, 2 * len(self.kind_ids))
            if self.cfg.capacity is not None:
                size = max(n, min(self.cfg.capacity, size))
            for name in ("kind_ids", "step_ids"):
                old = getattr(self, name)
                new = old.new_zeros(size)
                new[: len(old)] = old
                setattr(self, name, new)
        if self.cfg.ranking != "attention" or n <= len(self.score):
            return
        size = max(n, 16, 2 * len(self.score))
        if self.cfg.capacity is not None:
            size = max(n, min(self.cfg.capacity, size))
        for name in ("score", "obs_steps", "step_mean", "step_count"):
            old = getattr(self, name)
            new = old.new_zeros(size)
            new[: len(old)] = old
            setattr(self, name, new)

    def _ensure_workspace(self, hkv: int, span: int) -> torch.Tensor:
        if (
            self._work_out.ndim != 3
            or self._work_out.shape[1] < hkv
            or self._work_out.shape[2] < span
        ):
            prev = self._work_out.shape[2] if self._work_out.ndim == 3 else 0
            cap = max(span, 64, 2 * prev)
            self._work_out = torch.empty(
                (1, hkv, cap), dtype=torch.float32, device=self.device
            )
        return self._work_out[:, :hkv, :span]

    def append(self, start, ids, protected, decode=None):
        if start != self.logical:
            raise RuntimeError(
                f"non-contiguous forward at {start}, expected {self.logical}"
            )
        count = len(ids)
        if count == 0:
            return
        base = len(self.positions)
        self._reserve_buffers(base + count)
        kinds_chunk: list[int] = []
        steps_chunk: list[int] = []
        cursor = start
        end_pos = start + count

        # Vectorize prompt-span assignment by run rather than bisecting per token.
        if cursor < self.prompt_end:
            prompt_stop = min(end_pos, self.prompt_end)
            span_idx = bisect_right(self.ends, cursor)
            while cursor < prompt_stop:
                if span_idx < len(self.layout):
                    span_end, raw_kind, step = self.layout[span_idx]
                    seg_end = min(prompt_stop, span_end)
                else:
                    seg_end, raw_kind, step = prompt_stop, "unknown", self.decode_step
                if cursor < protected:
                    prot_end = min(seg_end, protected)
                    seg_len = prot_end - cursor
                    self.positions.extend(
                        (p, "fixed", step) for p in range(cursor, prot_end)
                    )
                    kinds_chunk.extend([FIXED_ID] * seg_len)
                    steps_chunk.extend([step] * seg_len)
                    self.fixed_count += seg_len
                    self.step = max(self.step, step)
                    cursor = prot_end
                if cursor < seg_end:
                    kind = raw_kind if raw_kind in KIND_TO_ID else "unknown"
                    kid = KIND_TO_ID[kind]
                    seg_len = seg_end - cursor
                    self.positions.extend(
                        (p, kind, step) for p in range(cursor, seg_end)
                    )
                    kinds_chunk.extend([kid] * seg_len)
                    steps_chunk.extend([step] * seg_len)
                    if kid == FIXED_ID:
                        self.fixed_count += seg_len
                    self.step = max(self.step, step)
                    cursor = seg_end
                if span_idx < len(self.layout) and cursor >= self.layout[span_idx][0]:
                    span_idx += 1

        # Generated tokens beyond prompt_end.
        if cursor < end_pos:
            offset = cursor - start
            for pos, token in enumerate(ids[offset:], cursor):
                if self.cfg.query_mode != "tool":
                    kind = "unknown"
                else:
                    piece = self.tokenizer.decode(
                        [int(token)], skip_special_tokens=False
                    )
                    in_call, _ = self.action.feed(piece)
                    in_think, _ = self.think.feed(piece)
                    if in_call:
                        kind = "tool_call"
                    elif in_think:
                        kind = "reasoning"
                    else:
                        kind = "answer"
                step = self.decode_step
                if pos < protected:
                    kind = "fixed"
                kid = KIND_TO_ID[kind]
                self.positions.append((pos, kind, step))
                kinds_chunk.append(kid)
                steps_chunk.append(step)
                self.fixed_count += kid == FIXED_ID
                self.step = max(self.step, step)

        self.kind_ids[base : base + count] = torch.tensor(
            kinds_chunk, dtype=torch.int8, device=self.device
        )
        self.step_ids[base : base + count] = torch.tensor(
            steps_chunk, dtype=torch.int32, device=self.device
        )
        self.logical += count
        self.peak = max(self.peak, len(self.positions))

    def wants_query(self, token_id):
        index = self.decoded
        self.decoded += 1
        if self.cfg.ranking == "recency":
            return False
        mode = self.cfg.query_mode
        return (
            mode == "all"
            or (mode == "tool" and self.positions[-1][1] == "tool_call")
            or (mode == "stride" and index % self.cfg.stride == 0)
        )

    @contextmanager
    def timed(self, name):
        if not self.cfg.measure:
            yield
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.timings[name] += time.perf_counter() - start

    def observe(self, layer, query):
        if layer not in self._active_layer_set:
            return
        with self.timed("score_seconds"):
            span = query.block_table.numel() * query.cache.shape[2]
            hkv = query.cache.shape[3]
            out = self._ensure_workspace(hkv, span)
            out[:, :, : query.length].zero_()
            self._work_len.fill_(query.length)
            self._work_seen.zero_()
            fn = action_scores if self.device.type == "cuda" else action_scores_ref
            fn(
                query.query.unsqueeze(0),
                query.cache,
                query.block_table.unsqueeze(0),
                self._work_len,
                query.logsumexp.contiguous().unsqueeze(0),
                out,
                self._work_seen,
                scale=query.scale,
            )
            # Max across KV heads preserves retrieval heads; multiplying by visible
            # length normalizes softmax dilution relative to a uniform 1/L baseline.
            row = out[0, :, : query.length].amax(0)
            row.mul_(float(query.length))
            if self.layer_peak is None:
                self.layer_peak = row.clone()
            else:
                torch.maximum(self.layer_peak, row, out=self.layer_peak)
            self.observed_layers += 1

    def end_query(self):
        if self.observed_layers != len(self.active_layers):
            raise RuntimeError("incomplete full-attention observation")
        with self.timed("score_seconds"):
            n = len(self.positions)
            self.step_count[:n] += 1
            cur = self.step_mean[:n]
            cur.add_((self.layer_peak - cur) / self.step_count[:n])
            self.step_queries += 1
            self.sampled += 1
            self.observed_layers = 0
            self.layer_peak = None

    def _commit_step_scores(self) -> None:
        if self.cfg.ranking != "attention" or self.step_queries == 0:
            return
        n = len(self.positions)
        seen = self.step_count[:n] > 0
        self.score[:n].mul_(self.cfg.step_decay)
        self.score[:n][seen] += self.step_mean[:n][seen]
        self.obs_steps[:n] += seen.to(torch.int32)
        self.step_mean[:n].zero_()
        self.step_count[:n].zero_()
        self.step_queries = 0

    def select_event(self, reason, *, reserve=0):
        self._pending_event = None
        with self.timed("select_seconds"):
            keep = self._select(reason, reserve)
        self._pending_event = self.events[-1]
        return keep

    def finish_turn(self, length, protected):
        return self.select_event("step")

    def next_boundary(self):
        return self.next_event

    def cold_boundary(self, protected: int) -> int | None:
        return self.initial_forward_boundary(
            {
                "observation_window": self.cfg.observation_window,
                "recent_turns": self.cfg.recent_turns,
                "watermark_ratio": self.cfg.watermark_ratio,
                "capacity": self.cfg.capacity,
            },
            self.block_size,
            self.cfg.capacity,
            list(self.layout),
            protected,
        )

    def record_compaction(
        self,
        *,
        occupied_pages,
        full_bytes,
        full_bytes_after,
        recurrent_bytes,
        freed_pages,
        peak_full_bytes,
    ):
        event = self._pending_event
        if event is None:
            return
        event.update(
            occupied_pages=list(occupied_pages),
            full_bytes=full_bytes,
            full_bytes_after=full_bytes_after,
            recurrent_bytes=recurrent_bytes,
            freed_pages=freed_pages,
            peak_full_bytes=max(peak_full_bytes, full_bytes),
        )
        self._pending_event = None

    def _compute_next_boundary(self, nonfixed_seen: int, retained: int) -> int:
        cap_delta = self.cfg.capacity - retained
        resident_nonfixed = retained - self.fixed_count
        wm_delta = self.cfg.next_watermark_delta(
            nonfixed_seen, resident_nonfixed, self.block_size, cap_delta
        )
        if wm_delta is not None and wm_delta < cap_delta:
            return self.logical + wm_delta
        return self.logical + cap_delta

    def _select_drop_slots(self, old: torch.Tensor, remove: int) -> torch.Tensor:
        total = old.numel()
        if remove >= total:
            return old
        weights = self.weight_lut[self.kind_ids[old].long()]
        if self.cfg.ranking == "recency":
            if self.cfg.type_weights is None:
                return old[:remove]
            order = torch.argsort(weights, stable=True)
            return old[order[:remove]]

        # Unobserved candidates start at uniform lift 1.0 so verified low-lift
        # boilerplate (< 1.0) drops first while verified high-lift clues survive.
        raw = torch.where(
            self.obs_steps[old] > 0,
            self.score[old],
            torch.ones_like(self.score[old]),
        )
        token_scores = raw * weights
        chunk = self.cfg.chunk_size
        if chunk <= 1:
            return old[torch.argsort(token_scores, stable=True)[:remove]]

        full_chunks = total // chunk
        rem = total % chunk
        parts = []
        if full_chunks > 0:
            blocks = token_scores[: full_chunks * chunk].view(full_chunks, chunk)
            parts.append(0.5 * blocks.amax(dim=1) + 0.5 * blocks.mean(dim=1))
        if rem > 0:
            tail = token_scores[full_chunks * chunk :]
            parts.append((0.5 * tail.amax() + 0.5 * tail.mean()).unsqueeze(0))
        chunk_scores = torch.cat(parts) if len(parts) > 1 else parts[0]
        chunk_order = torch.argsort(chunk_scores, stable=True)

        lengths = torch.full(
            (chunk_order.numel(),), chunk, dtype=torch.long, device=self.device
        )
        if rem > 0:
            lengths[chunk_order == full_chunks] = rem
        cum = torch.cumsum(lengths, dim=0)
        whole_count = int((cum <= remove).sum().item())
        taken = int(cum[whole_count - 1].item()) if whole_count > 0 else 0

        dropped_parts = []
        if whole_count > 0:
            whole = chunk_order[:whole_count]
            full_sel = whole[whole < full_chunks]
            if full_sel.numel() > 0:
                offsets = torch.arange(chunk, dtype=torch.long, device=self.device)
                indices = (full_sel.unsqueeze(1) * chunk + offsets).reshape(-1)
                dropped_parts.append(indices)
            if rem > 0 and bool((whole == full_chunks).any()):
                dropped_parts.append(
                    torch.arange(
                        full_chunks * chunk, total, dtype=torch.long, device=self.device
                    )
                )
        left = remove - taken
        if left > 0:
            b_idx = int(chunk_order[whole_count].item())
            lo = b_idx * chunk
            hi = min(lo + chunk, total)
            sub = lo + torch.argsort(token_scores[lo:hi], stable=True)[:left]
            dropped_parts.append(sub)
        selected = (
            torch.cat(dropped_parts) if len(dropped_parts) > 1 else dropped_parts[0]
        )
        return old[selected]

    def _select(self, reason, reserve):
        self._commit_step_scores()
        length = len(self.positions)
        n = self.logical - self.fixed_count
        k = length - self.fixed_count
        recent_floor = min(k, min(n, self.cfg.observation_window))
        budget = self.cfg.budget(n)
        excess = max(0, k - budget)
        nonfixed = (self.kind_ids[:length] != FIXED_ID).nonzero().flatten()

        recent = recent_floor
        wm_limit = self.cfg.watermark_limit(n, self.block_size)
        if (
            reason == "step"
            and self.cfg.recent_turns > 0
            and k > recent_floor
            and (wm_limit is None or k < wm_limit)
        ):
            min_step = max(1, self.step - self.cfg.recent_turns + 1)
            in_recent_turns = int((self.step_ids[nonfixed] >= min_step).sum().item())
            # Expand protection across recent turns while reserving half of the
            # logarithmic growth above W for older high-scoring evidence.
            recent_cap = max(recent_floor, (recent_floor + min(k, budget)) // 2)
            recent = min(recent_cap, max(recent_floor, in_recent_turns))

        if reason == "step":
            remove = excess if excess >= self.block_size else 0
        elif reason == "watermark":
            remove = min(k - recent, excess)
        elif reason in ("capacity", "pool_pressure"):
            # When the next forward cannot fit, make room even if less than a
            # page is evictable. Fixed messages and the W floor survive.
            remove = min(k - recent, max(excess, self.block_size, reserve))
        else:
            raise ValueError(f"unexpected PaceKV event: {reason}")

        keep = None
        measure_coverage = self.cfg.measure and self.cfg.ranking == "attention"
        old = nonfixed[: k - recent] if (remove or measure_coverage) else None
        if measure_coverage:
            unobserved = int((self.obs_steps[old] == 0).sum().item())
        if remove:
            drop = self._select_drop_slots(old, remove)
            mask = torch.ones(length, dtype=torch.bool, device=self.device)
            mask[drop] = False
            keep = mask.nonzero().flatten().expand(self.layers, -1)
            if self.first_eviction is None:
                self.first_eviction = self.logical

        retained = length - remove
        self.next_event = self._compute_next_boundary(n, retained)
        self.events.append(
            dict(
                reason=reason,
                logical=self.logical,
                step=self.step,
                nonfixed_seen=n,
                fixed=self.fixed_count,
                recent=recent,
                protected=self.fixed_count + recent,
                budget=budget,
                excess=excess,
                block_size=self.block_size,
                before=length,
                after=retained,
                peak=self.peak,
                queries=self.sampled,
                next_event=self.next_event,
            )
        )
        if measure_coverage:
            self.events[-1]["unobserved_old"] = unobserved
        if reason in ("step", "watermark"):
            self.peak = retained
        return keep

    def apply_keep(self, keep):
        ids = keep[0]
        self.positions = [self.positions[i] for i in ids.tolist()]
        n = len(ids)
        for vector in (self.kind_ids, self.step_ids):
            vector[:n] = vector[ids]
            vector[n:].zero_()
        if self.cfg.ranking == "attention":
            for vector in (self.score, self.obs_steps, self.step_mean, self.step_count):
                vector[:n] = vector[ids]
                vector[n:].zero_()

    def stats(self):
        return dict(
            logical=self.logical,
            sampled_queries=self.sampled,
            first_eviction=self.first_eviction,
            events=self.events,
            timing=dict(self.timings),
            session_starts=self.session_starts,
        )
