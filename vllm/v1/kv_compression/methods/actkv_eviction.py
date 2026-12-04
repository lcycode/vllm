# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""ActionLRFU scoring and selection for the vLLM ActKV policy."""

from __future__ import annotations

import torch

from .actkv_config import EvictionConfig


def reduce_heads(
    attn: torch.Tensor, n_kv_heads: int, how: str = "mean"
) -> torch.Tensor:
    """[Hq, S] attention probs of one query token -> [S] per-token score.

    Max over each GQA group (Algorithm 3, step 4), then reduce over KV heads.
    Also accepts [Hkv, S] (already group-reduced) when Hq == n_kv_heads.
    """
    hq, s = attn.shape
    g = hq // n_kv_heads
    per_kv = attn.view(n_kv_heads, g, s).amax(dim=1)
    if how == "mean":
        return per_kv.mean(0)
    if how == "max":
        return per_kv.amax(0)
    raise ValueError(how)


def top_p_mask(scores: torch.Tensor, p: float) -> torch.Tensor:
    """Bool mask of the smallest set of entries holding >= p of the total score mass
    (nucleus).
    """
    if scores.numel() == 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    total = scores.sum()
    if total <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    vals, order = torch.sort(scores, descending=True)
    csum = torch.cumsum(vals, 0)
    # include the entry that crosses the threshold
    n_keep = int(torch.searchsorted(csum, p * total).item()) + 1
    n_keep = min(n_keep, scores.numel())
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[order[:n_keep]] = True
    return mask & (scores > 0)


def _keep_indices(
    protected: int, length: int, chosen_rel: torch.Tensor, device
) -> torch.Tensor:
    prot = torch.arange(protected, device=device)
    return torch.cat([prot, chosen_rel + protected]).sort().values


class ActionLRFU:
    """ActKV Algorithm 1.

    Per layer and per cached token we keep:
      act[l, i]  mean attention paid to entry i by the current round's action
                 queries (max over GQA group, reduced over KV heads)
      ks[l, i]   keep score, updated once per compression step:
                 ks = decay * ks + act * hit,  hit = entry is in the top-p mass of act
    Compression keeps the protected prefix plus the top-`budget` keep scores.
    """

    name = "actkv"

    def __init__(self, cfg: EvictionConfig | None = None):
        self.cfg = cfg or EvictionConfig()
        self.head_reduce = self.cfg.head_reduce

    def reset(self, n_layers, device="cpu"):
        self.n_layers = n_layers
        self.device = device
        self.ks = torch.zeros(n_layers, 0, device=device)
        self.act = torch.zeros(n_layers, 0, device=device)
        self.n_act = 0

    @staticmethod
    def _grow(t: torch.Tensor, length: int) -> torch.Tensor:
        if t.shape[1] >= length:
            return t
        pad = t.new_zeros(t.shape[0], length - t.shape[1])
        return torch.cat([t, pad], 1)

    def begin_action(self):
        # accumulated state is reset on entry to each action region (Algorithm 3 note)
        self.act.zero_()
        self.n_act = 0

    def observe(self, scores, in_action):
        if not in_action:
            return
        length = max(s.numel() for s in scores)
        self.act = self._grow(self.act, length)
        cur = torch.zeros_like(self.act)
        for layer, s in enumerate(scores):
            cur[layer, : s.numel()] = s.float()
        self.n_act += 1
        self.act += (cur - self.act) / self.n_act  # incremental mean

    def update_scores(self, length: int, protected: int) -> None:
        """Algorithm 1 steps 2-4 (also exposed for tests)."""
        self.ks = self._grow(self.ks, length)[:, :length]  # Init(L_ora, 0) + Cat
        act = self._grow(self.act, length)[:, :length]
        for layer in range(self.n_layers):
            a = act[layer, protected:]
            hit = (
                top_p_mask(a, self.cfg.top_p)
                if self.n_act
                else torch.zeros_like(a, dtype=torch.bool)
            )
            ks = self.ks[layer, protected:]
            ks.mul_(self.cfg.decay)
            ks[hit] += a[hit]
        # Clear spent action scores. A turn without an action only applies decay.
        self.act.zero_()
        self.n_act = 0

    def select(self, length, protected, budget):
        self.update_scores(length, protected)
        return self.select_by_score(length, protected, budget)

    def select_by_score(self, length, protected, budget):
        """Rank resident slots by committed scores, with zero for new slots."""
        if length - protected <= budget:
            return None
        self.ks = self._grow(self.ks, length)
        keeps = []
        for layer in range(self.n_layers):
            chosen = torch.topk(self.ks[layer, protected:length], budget).indices
            keeps.append(_keep_indices(protected, length, chosen, self.device))
        return torch.stack(keeps)

    def apply_keep(self, keep):
        self.ks = torch.gather(self.ks, 1, keep)
        self.act = torch.gather(self._grow(self.act, int(keep.max()) + 1), 1, keep)
