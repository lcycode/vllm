# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU policy interface. One instance follows one exact token history."""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Self

import torch

from .markers import MarkerProfile
from .schedule import ScheduleOptions


@dataclass(frozen=True)
class PagedQuery:
    """Read-only view valid during observe(). Q and K already include RoPE."""

    query: torch.Tensor  # [query heads, head dim]
    cache: torch.Tensor  # [2, kernel pages, page size, KV heads, head dim]
    block_table: torch.Tensor  # kernel page ids covering this request
    length: int  # visible resident tokens, including the query itself
    logsumexp: torch.Tensor  # [query heads], from the same attention forward
    scale: float


@dataclass(frozen=True)
class PagedQueryBatch:
    """One layer, one action query per request, all fields in policy order."""

    query: torch.Tensor  # [requests, query heads, head dim]
    cache: torch.Tensor  # shared physical pages, as in PagedQuery
    block_table: torch.Tensor  # [requests, max kernel pages used in this batch]
    lengths: tuple[int, ...]  # resident lengths, available without a device sync
    seq_used: torch.Tensor  # the same lengths on device, int32
    logsumexp: torch.Tensor  # [requests, query heads]
    scale: float


class KVCompressionPolicy:
    """FullKV by default. Subclass to collect observations and select survivors.

    Logical positions never rewind when resident slots are compacted. The
    engine calls append() for forwarded tokens, then observe()/end_query() for
    selected decode queries, and on_sample() for the sample without KV yet.
    finish_turn() closes a normally completed request; it does not represent a
    prefill chunk or a transition between prompt spans.

    Each decode token passes through wants_query() before the forward. If it
    returns True, observe() receives the corresponding query from every full
    attention layer. The policy returns sorted resident indices to retain; the
    engine owns page tables, physical writes, and synchronization before pages
    can change ownership. apply_keep() follows successful physical compaction.
    """

    needs_logits = False
    tracks_forward = False

    def __init__(self, *, tokenizer, num_layers: int, device: torch.device, **options):
        if options:
            raise ValueError(f"Unknown compression policy options: {sorted(options)}")

    def configure_markers(self, markers: MarkerProfile) -> None:
        """Apply optional client text boundaries before the first model forward."""

    def bind_cache_geometry(self, block_size: int, max_model_len: int) -> None:
        """Set allocator granularity and the engine's logical context limit."""

    def scheduling(self) -> ScheduleOptions | None:
        """Return the session capacity, or None for sample-driven selection.

        ScheduleOptions is a public scheduler contract, not private policy
        configuration. capacity counts resident tokens, including protected
        tokens; the scheduler stops a forward where a session reaches it.
        Policies own budget formulas and selection. Implementations must
        return a valid positive capacity; TypedDict describes this obligation
        without adding runtime validation for third-party policies.
        """
        return None

    def start_prompt(self, layout, prompt_end: int, resume: bool, cause: str) -> None:
        """Bind the rendered prompt for a new request, preserving resumed scores.

        Layout spans use exclusive logical ends. An exact continuation retains
        policy history; a cold request starts with a newly constructed policy.
        """

    def append(
        self, start: int, ids: list[int], protected: int, decode: bool | None = None
    ) -> None:
        """Record a contiguous forward at logical start, excluding sampled tokens.

        Only policies with tracks_forward=True need this token history. The
        protected prefix counts resident slots and survives every compaction.
        """

    def wants_query(self, token_id: int) -> bool:
        return False

    def wants_layer(self, layer: int) -> bool:
        """Select which full-attention layers emit Q/LSE observations."""
        return True

    def observe(self, layer: int, query: PagedQuery) -> None:
        pass

    @classmethod
    def observe_batch(
        cls, layer: int, policies: list[Self], batch: PagedQueryBatch
    ) -> None:
        """Override for batched scoring. Existing observers get one row each."""
        size = batch.cache.shape[2]
        for i, (policy, length) in enumerate(zip(policies, batch.lengths)):
            pages = batch.block_table[i, : (length + size - 1) // size]
            policy.observe(
                layer,
                PagedQuery(
                    batch.query[i],
                    batch.cache,
                    pages,
                    length,
                    batch.logsumexp[i],
                    batch.scale,
                ),
            )

    def end_query(self) -> None:
        """Finish an observed decode token after all layers have run."""

    def record_logits(self, logits: torch.Tensor) -> None:
        pass

    def on_sample(
        self, token_id: int, length: int, protected: int
    ) -> torch.Tensor | None:
        """Observe a newly sampled token before its forward. Optionally select KV
        to compact immediately. length is the number of already resident slots.
        """
        return None

    def finish_turn(self, length: int, protected: int) -> torch.Tensor | None:
        """Sorted resident indices [full layers, retained tokens], or None."""
        return None

    def select_event(self, reason: str, *, reserve: int = 0) -> torch.Tensor | None:
        """Select survivors at a scheduler boundary or under page-pool pressure.

        Standard reasons are step, capacity, and pool_pressure.

        reserve is required headroom in resident tokens. Protected positions
        still survive when the requested headroom cannot be obtained. None
        means no selection, not a guarantee that the next allocation will fit;
        the scheduler handles an allocation that remains impossible.
        """
        return None

    def apply_keep(self, keep: torch.Tensor) -> None:
        """Remap policy state to the same resident indices as the engine."""

    def next_boundary(self) -> int | None:
        """Return the next logical exclusive capacity or watermark boundary.

        None leaves the scheduler's known limit unchanged. Callers need not
        know the policy's budget or event-storage format.
        """
        return None

    def cold_boundary(self, protected: int) -> int | None:
        """Return the initial forward boundary for a newly started session."""
        return None

    def record_compaction(
        self,
        *,
        occupied_pages: list[int],
        full_bytes: int,
        full_bytes_after: int,
        recurrent_bytes: int,
        freed_pages: int,
        peak_full_bytes: int,
    ) -> None:
        """Attach physical allocation measurements to the pending policy decision.

        The engine supplies actual allocator usage, including a decision that
        retained every slot. Policies own event storage and consume a pending
        decision at most once. peak_full_bytes covers the current model turn.
        """

    def timed(self, name: str) -> AbstractContextManager[None]:
        """Measure optional policy work; the default adds no synchronization."""
        return nullcontext()

    def stats(self) -> dict[str, Any]:
        return {}
