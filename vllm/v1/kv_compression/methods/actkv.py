# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""ActKV policy for the vLLM V1 paged compression interface."""

from __future__ import annotations

import torch

from ..action_region import ActionRegionDetector
from ..kernels.lse_attn import action_scores, action_scores_ref
from ..policy import KVCompressionPolicy, PagedQuery, PagedQueryBatch
from ..tp import tp_all_reduce, tp_world_size
from .actkv_budget import ConfidenceBudget, FixedBudget
from .actkv_config import BudgetConfig, EvictionConfig
from .actkv_eviction import ActionLRFU


class ActKVPolicy(KVCompressionPolicy):
    """Own action detection, per-layer ActionLRFU, and its retention budget.

    An action's queries update scores only when its closing sample arrives.
    That sample has no KV yet and is excluded from the selected resident slots.
    Turn completion discards an unfinished action's observations while keeping
    scores from completed actions for an exact continuation.
    """

    @staticmethod
    def label_prompt(tokenizer, ids, messages, render):
        """Protect the rendered initial instructions, including the tool schema."""
        first_turn = next(
            (i for i, m in enumerate(messages) if m["role"] in ("assistant", "tool")),
            len(messages),
        )
        fixed = len(ids)
        if first_turn:
            try:
                prefix = render(messages[:first_turn], False)
                tokens = tokenizer.encode(prefix, add_special_tokens=False)
                if tokens and ids[: len(tokens)] == tokens:
                    fixed = len(tokens)
            except ValueError:
                # Some templates only support rendering complete turns.
                pass
        spans = [[fixed, "fixed", 0]] if fixed else []
        if fixed < len(ids):
            spans.append([len(ids), "nonfixed", 1])
        return spans

    def __init__(
        self,
        *,
        tokenizer,
        num_layers: int,
        device: str | torch.device,
        budget: int | None = None,
        adaptive_budget: dict | None = None,
        eviction: dict | None = None,
        template: str = "qwen",
        action_end: str | None = None,
        action_start: str | None = None,
    ):
        if tokenizer is None:
            raise ValueError("ActKV needs a tokenizer to recognize action regions")
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("budget must be a positive integer")
        if budget is not None and adaptive_budget is not None:
            raise ValueError("choose a fixed budget or adaptive_budget")
        self.tokenizer = tokenizer
        self.detector = ActionRegionDetector.for_template(template)
        for attr, value in (("start", action_start), ("end", action_end)):
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"action_{attr} must be a non-empty string")
                setattr(self.detector, attr, value)
        self.policy = ActionLRFU(EvictionConfig(**(eviction or {})))
        if self.policy.head_reduce not in ("mean", "max"):
            raise ValueError("head_reduce must be mean or max")
        self.policy.reset(num_layers, device)
        self.budget = (
            FixedBudget(budget)
            if budget is not None
            else ConfidenceBudget(BudgetConfig(**(adaptive_budget or {})))
        )
        self.needs_logits = isinstance(self.budget, ConfidenceBudget)
        self.rows: list[torch.Tensor | None] = [None] * num_layers
        self.action_queries = 0
        self.last_action_queries = 0

    def configure_markers(self, markers) -> None:
        self.detector = ActionRegionDetector(*markers[:2])

    def wants_query(self, token_id: int) -> bool:
        if self.detector.inside:
            self.action_queries += 1
        return self.detector.inside

    def observe(self, layer: int, query: PagedQuery) -> None:
        batch = PagedQueryBatch(
            query.query.unsqueeze(0),
            query.cache,
            query.block_table.unsqueeze(0),
            (query.length,),
            query.query.new_full((1,), query.length, dtype=torch.int32),
            query.logsumexp.unsqueeze(0),
            query.scale,
        )
        self._score_rows(layer, [self], batch)

    @classmethod
    def observe_batch(
        cls, layer: int, policies: list[ActKVPolicy], batch: PagedQueryBatch
    ) -> None:
        span = batch.block_table.shape[1] * batch.cache.shape[2]
        # The Triton output row offset is int32. Preserve single-row observation
        # for larger workspaces and for derived policies with a custom observer.
        if (
            cls.observe is ActKVPolicy.observe
            and len(policies) * batch.cache.shape[3] * span <= 2**31 - 1
        ):
            try:
                cls._score_rows(layer, policies, batch)
                return
            except torch.OutOfMemoryError:
                # Release the padded workspace before retrying the rows separately.
                pass
        super().observe_batch(layer, policies, batch)

    @staticmethod
    def _score_rows(
        layer: int, policies: list[ActKVPolicy], batch: PagedQueryBatch
    ) -> None:
        device = batch.query.device
        span = batch.block_table.shape[1] * batch.cache.shape[2]
        scores = torch.zeros(
            len(policies),
            batch.cache.shape[3],
            span,
            dtype=torch.float32,
            device=device,
        )
        # ActionLRFU owns each session's running mean; recover just its current row.
        fn = action_scores if device.type == "cuda" else action_scores_ref
        fn(
            batch.query,
            batch.cache,
            batch.block_table,
            batch.seq_used,
            batch.logsumexp.contiguous(),
            scores,
            torch.zeros_like(batch.seq_used),
            scale=batch.scale,
        )
        for i, (policy, length) in enumerate(zip(policies, batch.lengths)):
            row = scores[i, :, :length]
            policy.rows[layer] = (
                row.mean(0) if policy.policy.head_reduce == "mean" else row.amax(0)
            )

    def end_query(self) -> None:
        rows = [row for row in self.rows if row is not None]
        if len(rows) != len(self.rows):
            raise RuntimeError("missing action query from a full-attention layer")
        if tp_world_size() > 1:
            stacked = torch.stack(rows, dim=0)
            op = "mean" if self.policy.head_reduce == "mean" else "max"
            stacked = tp_all_reduce(stacked, op=op)
            rows = list(stacked.unbind(0))
        self.policy.observe(rows, in_action=True)
        self.rows = [None] * len(self.rows)

    def record_logits(self, logits: torch.Tensor) -> None:
        self.budget.record(logits)

    def on_sample(
        self, token_id: int, length: int, protected: int
    ) -> torch.Tensor | None:
        piece = self.tokenizer.decode([token_id], skip_special_tokens=False)
        _, entered = self.detector.feed(piece)
        if entered:
            self.policy.begin_action()
        if not self.detector.closed:
            return None
        self.detector.closed = False
        self.policy.update_scores(length, protected)
        if length - protected <= self.budget.current:
            return None
        return self.policy.select_by_score(length, protected, self.budget.next_budget())

    def finish_turn(self, length: int, protected: int) -> torch.Tensor | None:
        self.detector.reset()
        self.last_action_queries, self.action_queries = self.action_queries, 0
        if self.policy.n_act:
            self.policy.begin_action()  # Discard a truncated region's attention.
        return None

    def apply_keep(self, keep: torch.Tensor) -> None:
        self.policy.apply_keep(keep)

    def stats(self) -> dict:
        return {
            "budget": self.budget.current,
            "action_queries": self.last_action_queries,
        }
