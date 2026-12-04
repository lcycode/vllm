# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Session-local progressive eviction over a shared set of resident positions."""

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
from .pacekv_config import KINDS, TurnBudgetConfig, category, pacekv_config, quotas
from .pacekv_labels import prompt_layout


class PaceKVPolicy(KVCompressionPolicy):
    """Own logical history, attention ranking, and progressive retention rules.

    Forward limits and compaction receipts are the engine-facing contract.
    Whether selection uses turn-end logarithmic budgets or legacy watermarks
    is internal to this policy; both preserve fixed and recent positions.
    """

    label_prompt = staticmethod(prompt_layout)
    tracks_forward = True

    def __init__(self, *, tokenizer, num_layers, device, markers=None, **options):
        self.cfg = pacekv_config(options)
        self.at_turn_end = isinstance(self.cfg, TurnBudgetConfig)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.layers = num_layers
        self.positions = []  # ordered (logical position, text subtype, step)
        self.fixed_count = 0  # fixed positions are always resident
        self.original = Counter()  # original token counts, including evicted entries
        self.logical = self.step = self.decoded = self.sampled = 0
        self.events = []
        self._pending_event = None
        self.next_event = None
        self.first_eviction = None
        self.mean = torch.empty(0, dtype=torch.float32, device=self.device)
        self.count = torch.empty(0, dtype=torch.int32, device=self.device)
        self.configure_markers(self.default_markers(markers))
        self.layout = self.ends = ()
        self.layer_sum = None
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

    def configure_markers(self, markers) -> None:
        action_start, action_end, think_start, think_end = markers
        self.action = ActionRegionDetector(action_start, action_end)
        self.think = ActionRegionDetector(think_start, think_end)

    def bind_cache_geometry(self, block_size, max_model_len):
        """Use allocator pages, which can contain several attention kernel pages."""
        self.block_size = block_size
        if self.at_turn_end:
            self.cfg.capacity = min(self.cfg.capacity or max_model_len, max_model_len)

    def scheduling(self) -> ScheduleOptions:
        c = self.cfg
        if self.at_turn_end:
            return dict(trigger="turn_end", capacity=c.capacity, early=False)
        return dict(
            initial=c.initial_watermark,
            capacity=c.capacity,
            early=c.early,
            trigger=c.trigger,
            window=c.window,
            warmup=c.warmup,
        )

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

    def _reserve_scores(self, n):
        if self.cfg.ranking != "attention" or n <= len(self.mean):
            return
        size = max(n, 16, 2 * len(self.mean))
        if self.cfg.capacity is not None:
            size = min(self.cfg.capacity, size)
        for name in ("mean", "count"):
            old = getattr(self, name)
            new = old.new_zeros(size)
            new[: len(old)] = old
            setattr(self, name, new)

    def append(self, start, ids, protected, decode=None):
        if start != self.logical:
            raise RuntimeError(
                f"non-contiguous forward at {start}, expected {self.logical}"
            )
        for pos, token in enumerate(ids, start):
            if pos < self.prompt_end:
                idx = bisect_right(self.ends, pos)
                if idx < len(self.layout):
                    _, kind, step = self.layout[idx]
                else:
                    kind, step = "unknown", self.decode_step
            elif self.at_turn_end and self.cfg.query_mode != "tool":
                # Uniform sampling only needs to know that generated KV is
                # nonfixed. Avoid decoding text markers for every model token.
                kind, step = "unknown", self.decode_step
            else:
                piece = self.tokenizer.decode([int(token)], skip_special_tokens=False)
                in_call, _ = self.action.feed(piece)
                in_think, _ = self.think.feed(piece)
                kind = "tool_call" if in_call else "reasoning" if in_think else "answer"
                step = self.decode_step
            if pos < protected:
                kind = "fixed"
            self.positions.append((pos, kind, step))
            if self.at_turn_end:
                self.fixed_count += kind == "fixed"
            else:
                self.original[category(kind), step] += 1
            self.step = max(self.step, step)
        self.logical += len(ids)
        self.peak = max(self.peak, len(self.positions))
        self._reserve_scores(len(self.positions))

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
        with self.timed("score_seconds"):
            span = query.block_table.numel() * query.cache.shape[2]
            out = self.mean.new_zeros((1, query.cache.shape[3], span))
            length = torch.tensor([query.length], dtype=torch.int32, device=self.device)
            fn = action_scores if self.device.type == "cuda" else action_scores_ref
            fn(
                query.query.unsqueeze(0),
                query.cache,
                query.block_table.unsqueeze(0),
                length,
                query.logsumexp.contiguous().unsqueeze(0),
                out,
                torch.zeros_like(length),
                scale=query.scale,
            )
            row = out[0, :, : query.length].mean(0)
            if layer == 0:
                self.layer_sum = row
            else:
                self.layer_sum.add_(row)
            self.observed_layers += 1

    def end_query(self):
        if self.observed_layers != self.layers:
            raise RuntimeError("incomplete full-attention observation")
        with self.timed("score_seconds"):
            n = len(self.positions)
            self.count[:n] += 1
            mean = self.mean[:n]
            mean.add_((self.layer_sum.div_(self.layers) - mean) / self.count[:n])
            self.sampled += 1
            self.observed_layers = 0
            self.layer_sum = None

    def select_event(self, reason, next_step=None, *, reserve=0):
        self._pending_event = None
        with self.timed("select_seconds"):
            if self.at_turn_end:
                keep = self._select_turn_budget(reason, reserve)
            else:
                keep = self._select(reason, next_step)
        self._pending_event = self.events[-1]
        return keep

    def finish_turn(self, length, protected):
        if self.at_turn_end:
            return self.select_event("step")
        self._pending_event = None
        return None

    def next_boundary(self):
        return self.next_event, self.first_eviction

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
        )
        if self.at_turn_end:
            event["peak_full_bytes"] = max(peak_full_bytes, full_bytes)
        self._pending_event = None

    def _select_turn_budget(self, reason, reserve):
        # n is lifetime nonfixed input; k counts only surviving nonfixed slots.
        length = len(self.positions)
        n = self.logical - self.fixed_count
        k = length - self.fixed_count
        recent = min(n, self.cfg.observation_window)
        budget = self.cfg.budget(n)
        excess = max(0, k - budget)
        if reason == "step":
            remove = excess if excess >= self.block_size else 0
        elif reason in ("capacity", "pool_pressure"):
            # When the next forward cannot fit, make room even if less than a
            # page is evictable. Fixed messages and the recent window survive.
            remove = min(k - recent, max(excess, self.block_size, reserve))
        else:
            raise ValueError(f"unexpected turn budget event: {reason}")

        keep = None
        measure_coverage = self.cfg.measure and self.cfg.ranking == "attention"
        if remove or measure_coverage:
            nonfixed = [
                slot
                for slot, (_, kind, _) in enumerate(self.positions)
                if kind != "fixed"
            ]
            old = torch.tensor(
                nonfixed[: k - recent], device=self.device, dtype=torch.long
            )
        if measure_coverage:
            unobserved = int((self.count[old] == 0).sum().item())
        if remove:
            if self.cfg.ranking == "attention":
                scores = self.mean[old].masked_fill(self.count[old] == 0, -torch.inf)
                # Stable ascending order drops the oldest first on a tie.
                old = old[torch.argsort(scores, stable=True)]
            mask = torch.ones(length, dtype=torch.bool, device=self.device)
            mask[old[:remove]] = False
            keep = mask.nonzero().flatten().expand(self.layers, -1)
            if self.first_eviction is None:
                self.first_eviction = self.logical

        retained = length - remove
        self.next_event = self.logical + self.cfg.capacity - retained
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
        if reason == "step":
            self.peak = retained
        return keep

    def _select(self, reason, next_step):
        step = max(self.step, next_step or 0)
        cutoff = step - self.cfg.window
        original = {k: 0 for k in KINDS}
        for (kind, owner), count in self.original.items():
            if kind != "fixed" and owner < cutoff:
                original[kind] += count
        groups = {k: [] for k in KINDS}
        protected = []
        for slot, (_, kind, owner) in enumerate(self.positions):
            if kind == "fixed" or owner >= cutoff:
                protected.append(slot)
            else:
                groups[category(kind)].append(slot)
        c = self.cfg
        high = c.watermark(self.logical, len(protected))
        resident = {k: len(v) for k, v in groups.items()}
        # Fixed positions already have their full quota in the protected set.
        ratios = {k: c.ratio(k, self.logical) for k in ("fixed", *KINDS)}
        budget = max(0, high - c.headroom - len(protected))
        # Step and early probes during warmup only become limiting at hard capacity.
        if reason != "watermark" and self.logical <= c.warmup and not c.early:
            budget = max(0, c.capacity - len(protected))
        target, take = quotas(original, resident, ratios, budget)
        length = len(self.positions)
        keep = None
        retained = len(protected) + sum(take.values())
        if retained < length:
            selected = [torch.tensor(protected, device=self.device, dtype=torch.long)]
            for k, indices in groups.items():
                if take[k] == 0:
                    continue
                ids = torch.tensor(indices[::-1], device=self.device)
                if c.ranking == "attention" and take[k] < len(ids):
                    order = torch.argsort(self.mean[ids], stable=True, descending=True)
                    ids = ids[order[: take[k]]]
                selected.append(ids[: take[k]])
            keep = torch.cat(selected).sort().values.expand(self.layers, -1)
            if self.first_eviction is None:
                self.first_eviction = self.logical
        next_limit = c.capacity if c.trigger == "step" else high
        self.next_event = self.logical + next_limit - retained
        self.events.append(
            dict(
                reason=reason,
                logical=self.logical,
                step=step,
                protected=len(protected),
                original=original,
                resident=resident,
                target_ratio=ratios,
                target=target,
                kept=take,
                before=length,
                after=retained,
                peak=self.peak,
                queries=self.sampled,
                next_event=self.next_event,
            )
        )
        self.peak = retained
        return keep

    def apply_keep(self, keep):
        ids = keep[0]
        self.positions = [self.positions[i] for i in ids.tolist()]
        if self.cfg.ranking == "attention":
            n = len(ids)
            for vector in (self.mean, self.count):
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
