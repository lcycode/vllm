# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident addressing against native runner batches and cache storage."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheTensor,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.kv_compression.pages import compact_layer, kernel_pages
from vllm.v1.kv_compression.worker import paged_cache_view, resident_slot_mappings
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers


def test_resident_slots_preserve_logical_positions_and_recurrent_state():
    batch = InputBatch.make_dummy(
        2, 4, InputBuffers(2, 6, torch.device("cpu")), is_padding=False
    )
    positions = torch.tensor([100, 101, 7, 8, -999, -999])
    logical_lengths = torch.tensor([102, 9], dtype=torch.int32)
    batch = replace(
        batch,
        req_ids=["resumed", "other"],
        idx_mapping=torch.tensor([5, 2]),
        idx_mapping_np=np.array([5, 2]),
        num_tokens_after_padding=6,
        positions=positions,
        seq_lens=logical_lengths,
    )
    # Gathered rows follow the batch, independently of persistent state slots.
    # Only two resident blocks exist, so indexing by logical position would
    # run past this table rather than merely produce a different slot.
    tables = (torch.tensor([[2, 0], [3, 1]]), torch.tensor([[5], [6]]))
    out = torch.full((2, 8), 999, dtype=torch.int64)
    slots = resident_slot_mappings(batch, tables, {0: 4}, [96, 4], out)

    assert slots.tolist() == [[0, 1, 15, 4, -1, -1], [-1] * 6]
    assert out[:, 6:].tolist() == [[-1, -1], [-1, -1]]
    assert batch.positions.tolist() == [100, 101, 7, 8, -999, -999]
    assert batch.seq_lens.tolist() == [102, 9]
    assert tables[1].tolist() == [[5], [6]]


def test_native_cache_view_preserves_protected_prefix_through_repeated_moves():
    # Native FA storage is [pages, heads, slots, K+V], with interleaved K/V
    # inside each head. Use a strided backing tensor as in the real allocator.
    native = torch.arange(4 * 4 * 2 * 6, dtype=torch.float16).reshape(4, 4, 2, 6)
    native = native.permute(0, 2, 1, 3)
    cache = paged_cache_view(native)
    assert cache.shape == (2, 4, 4, 2, 3)
    assert cache.data_ptr() == native.data_ptr()
    pages = torch.tensor([2, 0])
    original = cache[:, pages].reshape(2, 8, 2, 3).clone()

    compact_layer(cache, pages, torch.tensor([0, 1, 4, 6, 7]), protected=2)
    first = cache[:, pages].reshape(2, 8, 2, 3)[:, :5]
    assert torch.equal(first, original[:, [0, 1, 4, 6, 7]])
    compact_layer(cache, pages, torch.tensor([0, 1, 4]), protected=2)
    second = cache[:, pages].reshape(2, 8, 2, 3)[:, :3]
    assert torch.equal(second, original[:, [0, 1, 7]])
    # Writes through the view are visible through the exact native attention
    # storage, rather than through an accidentally materialized tensor.
    assert torch.equal(native[2, :, 0, :3], original[0, 0])
    assert torch.equal(native[2, :, 0, 3:], original[1, 0])


def test_native_subpages_compact_only_the_owned_allocator_pages():
    spec = FullAttentionSpec(
        block_size=8, num_kv_heads=2, head_size=3, dtype=torch.float16
    )
    placement = KVCacheTensor(
        size=spec.page_size_bytes * 3 * 2,
        layers=["attention", "other-layer"],
        layer_stride=spec.page_size_bytes * 3,
        block_stride=spec.page_size_bytes,
    )
    raw = torch.zeros(placement.size, dtype=torch.int8)
    native, other = create_kv_cache_views(
        raw, spec, 3, KVCacheLayout.LBHNC, placement, kernel_block_size=4
    )
    other.fill_(-123)
    cache = paged_cache_view(native)
    cache.copy_(torch.arange(cache.numel()).reshape(cache.shape))
    # The allocator owns blocks 2 and 0. FA views each one as two 4-token
    # kernel pages; block 1 is unrelated and must remain untouched.
    pages = kernel_pages([2, 0], spec.block_size, cache)
    assert pages.tolist() == [4, 5, 0, 1]
    unrelated = cache[:, [2, 3]].clone()
    original = cache[:, pages].reshape(2, 16, 2, 3).clone()
    keep = torch.tensor([0, 1, 7, 8, 15])
    compact_layer(cache, pages, keep, protected=2)

    actual = cache[:, pages].reshape(2, 16, 2, 3)[:, : len(keep)]
    assert torch.equal(actual, original[:, keep])
    assert torch.equal(cache[:, [2, 3]], unrelated)
    assert bool((other == -123).all())


@pytest.mark.parametrize("shape", [(2, 4, 4, 2, 3), (4, 2, 4, 7)])
def test_cache_view_rejects_unsupported_layouts(shape):
    with pytest.raises(ValueError, match="native FlashAttention"):
        paged_cache_view(torch.zeros(shape))
