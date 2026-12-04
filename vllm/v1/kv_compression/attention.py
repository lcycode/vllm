# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in attention observations, isolated from the native warmup path."""


def observe_attention(observer, query, cache, **kwargs):
    """Observe Q and the LSE produced by the same paged attention forward.

    Compression is synchronous and eager. Only requested observation steps
    allocate LSE; ordinary forwards keep the upstream kernel and warmup path.
    """
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

    output, lse = flash_attn_varlen_func(**kwargs, return_softmax_lse=True)
    observer(query, cache, kwargs["block_table"], lse, kwargs["softmax_scale"])
    return output
