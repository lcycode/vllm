# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Session-local PaceKV eviction over a shared set of resident positions."""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager

import torch

from ..kernels.lse_attn import action_scores, action_scores_ref
from ..policy import KVCompressionPolicy
from ..schedule import ScheduleOptions
from ..tp import tp_all_reduce
from .pacekv_config import pacekv_config
from .pacekv_labels import prompt_layout


class PaceKVPolicy(KVCompressionPolicy):
    """Own turn observation window, step-level retrieval lift, and block budgets.

    Fixed instructions and the most recent T interaction turns survive ordinary
    turn-end compaction; older nonfixed history independently competes for the
    block-granular logarithmic budget B(M_old).
    """

    tracks_forward = True
    label_prompt = staticmethod(prompt_layout)

    def __init__(self, *, tokenizer, num_layers, device, **options):
        self.cfg = pacekv_config(options)
        self.device = torch.device(device)
        self.layers = num_layers
        self.active_layers = self.cfg.selected_layers(num_layers)
        self._active_layer_set = frozenset(self.active_layers)
        self.positions: list[int] = []
        self.step_nonfixed: Counter[int] = Counter()
        self.fixed_count = 0
        self.logical = self.step = self.decoded = self.sampled = 0
        self.step_queries = 0
        self.events = []
        self._pending_event = None
        self.next_event = None
        self.first_eviction = None
        self.is_fixed = torch.empty(0, dtype=torch.bool, device=self.device)
        self.step_ids = torch.empty(0, dtype=torch.int32, device=self.device)
        self.score = torch.empty(0, dtype=torch.float32, device=self.device)
        self.obs_steps = torch.empty(0, dtype=torch.int32, device=self.device)
        self.step_mean = torch.empty(0, dtype=torch.float32, device=self.device)
        self.step_count = torch.empty(0, dtype=torch.int32, device=self.device)
        self._work_out = torch.empty(0, dtype=torch.float32, device=self.device)
        self._work_len = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._work_seen = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.layout = self.ends = ()
        self.prompt_end = 0
        self.decode_step = 1
        self.layer_peak: torch.Tensor | None = None
        self.observed_layers = 0
        self.timings = Counter()
        self.peak = 0
        self.session_starts = []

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

    def bind_cache_geometry(self, block_size, max_model_len):
        """Use allocator pages, which are PaceKV's logical budget unit."""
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

    def _reserve_buffers(self, n: int) -> None:
        if n > len(self.is_fixed):
            size = max(n, 16, 2 * len(self.is_fixed))
            if self.cfg.capacity is not None:
                size = max(n, min(self.cfg.capacity, size))
            for name in ("is_fixed", "step_ids"):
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
        fixed_chunk: list[bool] = []
        steps_chunk: list[int] = []
        cursor = start
        end_pos = start + count

        if cursor < self.prompt_end:
            prompt_stop = min(end_pos, self.prompt_end)
            span_idx = bisect_right(self.ends, cursor)
            while cursor < prompt_stop:
                if span_idx < len(self.layout):
                    span_end, kind, step = self.layout[span_idx]
                    seg_end = min(prompt_stop, span_end)
                else:
                    seg_end, kind, step = prompt_stop, "nonfixed", self.decode_step
                if cursor < protected:
                    prot_end = min(seg_end, protected)
                    seg_len = prot_end - cursor
                    fixed_chunk.extend([True] * seg_len)
                    steps_chunk.extend([step] * seg_len)
                    self.fixed_count += seg_len
                    self.step = max(self.step, step)
                    cursor = prot_end
                if cursor < seg_end:
                    seg_fixed = kind == "fixed"
                    seg_len = seg_end - cursor
                    fixed_chunk.extend([seg_fixed] * seg_len)
                    steps_chunk.extend([step] * seg_len)
                    if seg_fixed:
                        self.fixed_count += seg_len
                    else:
                        self.step_nonfixed[step] += seg_len
                    self.step = max(self.step, step)
                    cursor = seg_end
                if span_idx < len(self.layout) and cursor >= self.layout[span_idx][0]:
                    span_idx += 1

        if cursor < end_pos:
            step = self.decode_step
            if cursor < protected:
                prot_end = min(end_pos, protected)
                seg_len = prot_end - cursor
                fixed_chunk.extend([True] * seg_len)
                steps_chunk.extend([step] * seg_len)
                self.fixed_count += seg_len
                cursor = prot_end
            if cursor < end_pos:
                seg_len = end_pos - cursor
                fixed_chunk.extend([False] * seg_len)
                steps_chunk.extend([step] * seg_len)
                self.step_nonfixed[step] += seg_len
            self.step = max(self.step, step)

        self.positions.extend(range(start, end_pos))
        self.is_fixed[base : base + count] = torch.tensor(
            fixed_chunk, dtype=torch.bool, device=self.device
        )
        self.step_ids[base : base + count] = torch.tensor(
            steps_chunk, dtype=torch.int32, device=self.device
        )
        self.logical += count
        self.peak = max(self.peak, len(self.positions))

    def wants_query(self, token_id):
        index = self.decoded
        self.decoded += 1
        return self.cfg.ranking == "attention" and index % self.cfg.stride == 0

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
            self.layer_peak = tp_all_reduce(self.layer_peak, op="max")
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
                "recent_turns": self.cfg.recent_turns,
                "history_blocks": self.cfg.history_blocks,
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
        if remove >= old.numel() or self.cfg.ranking == "recency":
            return old[:remove]
        # Rank by mean step lift over observed steps: a cumulative sum would favor
        # older slots merely for being observed longer, and only the mean shares
        # the per-step unit of the uniform 1.0 prior for unobserved candidates.
        steps = self.obs_steps[old]
        scores = torch.where(
            steps > 0,
            self.score[old] / steps.clamp_min(1),
            torch.ones_like(self.score[old]),
        )
        return old[torch.argsort(scores, stable=True)[:remove]]

    def _select(self, reason, reserve):
        self._commit_step_scores()
        q = self.block_size
        length = len(self.positions)
        n = self.logical - self.fixed_count
        k = length - self.fixed_count
        nonfixed = (~self.is_fixed[:length]).nonzero().flatten()

        m_total = (n + q - 1) // q if n > 0 else 0
        wm_blocks = self.cfg.watermark_blocks(m_total)
        wm_limit = wm_blocks * q if wm_blocks is not None else None
        floor_recent = min(k, self.cfg.history_blocks * q)

        if reason == "step" and (wm_limit is None or k < wm_limit):
            if self.cfg.recent_turns > 0:
                min_recent = max(0, self.step - self.cfg.recent_turns + 1)
                recent_mask = self.step_ids[nonfixed] >= min_recent
                old = nonfixed[~recent_mask]
                recent = int(recent_mask.sum().item())
                n_recent = sum(
                    cnt for s, cnt in self.step_nonfixed.items() if s >= min_recent
                )
                n_old = max(0, n - n_recent)
                m_old = (n_old + q - 1) // q if n_old > 0 else 0
                hist_budget_blocks = self.cfg.budget_blocks(m_old)
                hist_budget_tokens = hist_budget_blocks * q
                k_old = old.numel()
                target_len = self.fixed_count + recent + min(k_old, hist_budget_tokens)
                cur_blocks = (length + q - 1) // q if length > 0 else 0
                target_blocks = (target_len + q - 1) // q if target_len > 0 else 0
                excess = max(0, k_old - hist_budget_tokens)
                remove = (length - target_len) if cur_blocks > target_blocks else 0
                budget_tokens = recent + hist_budget_tokens
            else:
                recent = floor_recent
                old = nonfixed[: k - recent]
                m_old = m_total
                hist_budget_blocks = self.cfg.budget_blocks(m_total)
                hist_budget_tokens = hist_budget_blocks * q
                target_len = self.fixed_count + min(k, hist_budget_tokens)
                cur_blocks = (length + q - 1) // q if length > 0 else 0
                target_blocks = (target_len + q - 1) // q if target_len > 0 else 0
                excess = max(0, k - hist_budget_tokens)
                remove = (
                    min(k - recent, length - target_len)
                    if cur_blocks > target_blocks
                    else 0
                )
                budget_tokens = hist_budget_tokens
        elif reason in ("step", "watermark"):
            recent = floor_recent
            old = nonfixed[: k - recent]
            m_old = m_total
            hist_budget_blocks = self.cfg.budget_blocks(m_total)
            budget_tokens = hist_budget_blocks * q
            excess = max(0, k - budget_tokens)
            remove = min(k - recent, excess)
        elif reason in ("capacity", "pool_pressure"):
            recent = floor_recent
            old = nonfixed[: k - recent]
            m_old = m_total
            hist_budget_blocks = self.cfg.budget_blocks(m_total)
            budget_tokens = hist_budget_blocks * q
            excess = max(0, k - budget_tokens)
            remove = min(k - recent, max(excess, q, reserve))
        else:
            raise ValueError(f"unexpected PaceKV event: {reason}")

        keep = None
        measure_coverage = self.cfg.measure and self.cfg.ranking == "attention"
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
                history_seen_blocks=m_old,
                history_budget_blocks=hist_budget_blocks,
                fixed=self.fixed_count,
                recent=recent,
                protected=self.fixed_count + recent,
                budget=budget_tokens,
                excess=excess,
                block_size=q,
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
        for vector in (self.is_fixed, self.step_ids):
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
