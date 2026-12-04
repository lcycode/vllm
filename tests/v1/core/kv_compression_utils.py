# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import torch

from vllm.v1.kv_compression import worker
from vllm.v1.kv_compression.policy import KVCompressionPolicy


class KeepLast(KVCompressionPolicy):
    def finish_turn(self, length, protected):
        keep = list(range(protected))
        if length > protected:
            keep.append(length - 1)
        return torch.tensor([keep], dtype=torch.long)


def bind_cpu_worker(cache, monkeypatch, *, protected_tokens=None, factory=None):
    """Use the real page operations on a CPU tensor for full-attention group 0."""
    config = cache.kv_cache_config
    block_size = config.kv_cache_groups[0].kv_cache_spec.block_size
    native_kv = torch.zeros(config.num_blocks, 1, block_size, 2)
    kv = worker.paged_cache_view(native_kv)
    adapter = worker.CompressionRunner.__new__(worker.CompressionRunner)
    adapter.active, adapter.parked = {}, {}
    adapter.full_groups = {0: block_size}
    adapter.query_rows, adapter.logit_rows, adapter.collecting = [], [], False

    def new_policy():
        if factory is None:
            return KeepLast(tokenizer=None, num_layers=1, device="cpu")
        policy = factory()
        policy.bind_cache_geometry(block_size, cache.max_model_len)
        return policy

    adapter.new_policy = new_policy
    adapter.page_sizes = [
        group.kv_cache_spec.page_size_bytes * len(group.layer_names)
        for group in config.kv_cache_groups
    ]
    adapter.layers = [(0, SimpleNamespace(kv_cache=native_kv))]
    # This double replaces the external GPU worker, including its persistent
    # request slots. Page ownership and copies still use the real managers and
    # native cache layout. Refresh appends before each controller-to-worker RPC.
    indices = {}
    counts = np.zeros((len(config.kv_cache_groups), 1024), dtype=np.int32)
    adapter.runner = SimpleNamespace(
        device=torch.device("cpu"),
        req_states=SimpleNamespace(req_id_to_index=indices),
        block_tables=SimpleNamespace(num_blocks=SimpleNamespace(np=counts)),
    )
    stub = SimpleNamespace(model_runner=SimpleNamespace(kv_compression=adapter))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)

    def rpc(method, args):
        if method is worker.initialize_worker:
            return [
                (adapter.full_groups, new_policy().scheduling())
                if factory
                else adapter.full_groups
            ]
        for manager in cache.managers:
            for req_id in manager.req_to_blocks:
                indices.setdefault(req_id, len(indices))
        for gid, manager in enumerate(cache.managers):
            for req_id, blocks in manager.req_to_blocks.items():
                counts[gid, indices[req_id]] = len(blocks)
        return [method(stub, *args)]

    cache.bind(
        rpc, {"policy": "example.KeepLast", "protected_tokens": protected_tokens}
    )
    return adapter, kv
