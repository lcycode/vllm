# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real V1 allocator and worker lifecycle, with CPU tensors in place of CUDA."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config

from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.kv_compression import get_compression_scheduler, worker
from vllm.v1.kv_compression.inputs import prepare_compression_input
from vllm.v1.kv_compression.scheduler import CompressionScheduler, SessionCacheManager
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .kv_compression_utils import bind_cpu_worker


@pytest.fixture
def model_config(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm-cache"))
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    return ModelConfig(
        model=str(tmp_path),
        dtype="float32",
        enforce_eager=True,
        skip_tokenizer_init=True,
    )


def test_input_metadata_respects_config_and_preserves_sampling_args():
    params = SamplingParams(skip_clone=True, extra_args={"custom": 1})
    spans = [[1, "fixed", 0]]
    inputs = {"type": "token", "prompt_token_ids": [1], "kv_prompt_spans": spans}
    clone = params.clone()
    prepare_compression_input(SimpleNamespace(additional_config={}), clone, inputs)
    assert clone.extra_args == {"custom": 1}
    enabled = SimpleNamespace(additional_config={"kv_compression": {}})
    prepare_compression_input(enabled, clone, inputs)
    assert clone.extra_args == {"custom": 1, "kv_prompt_spans": spans}
    assert params.extra_args == {"custom": 1}


@pytest.mark.parametrize("count", [-1, True, 1.5, "2"])
def test_reject_invalid_request_protection(count):
    config = SimpleNamespace(additional_config={"kv_compression": {}})
    params = SamplingParams(extra_args={"kv_protected_tokens": count})
    with pytest.raises(ValueError, match="kv_protected_tokens"):
        prepare_compression_input(config, params, {"type": "token"})


@pytest.mark.parametrize(
    "markers", ["<think>", ["<think>"], ["a", "b", "c", ""], ["a", "b", "c", 0]]
)
def test_reject_invalid_marker_profile(markers):
    config = SimpleNamespace(additional_config={"kv_compression": {}})
    params = SamplingParams(extra_args={"kv_markers": markers})
    with pytest.raises(ValueError, match="kv_markers"):
        prepare_compression_input(config, params, {"type": "token"})


def test_compression_scheduler_selection(monkeypatch, model_config):
    from vllm.platforms import current_platform
    from vllm.v1.core.sched.scheduler import Scheduler

    config = VllmConfig(model_config=model_config, device_config=DeviceConfig("cpu"))
    monkeypatch.delenv("VLLM_KV_COMPRESSION_EVENT_LOG", raising=False)
    assert get_compression_scheduler(config) is None
    monkeypatch.setenv("VLLM_KV_COMPRESSION_EVENT_LOG", "/tmp/kv-events.jsonl")
    from vllm.v1.kv_compression.monitoring.tracing_scheduler import (
        TracingAsyncScheduler,
        TracingScheduler,
    )

    config.scheduler_config.async_scheduling = True
    assert get_compression_scheduler(config) is TracingAsyncScheduler
    config.scheduler_config.async_scheduling = False
    assert get_compression_scheduler(config) is TracingScheduler
    config.additional_config = {"kv_event_log": None}
    assert get_compression_scheduler(config) is None
    monkeypatch.delenv("VLLM_KV_COMPRESSION_EVENT_LOG", raising=False)
    config.additional_config = {"kv_compression": {"policy": "example.KeepLast"}}
    config.scheduler_config.async_scheduling = False
    config.cache_config.enable_prefix_caching = False
    config.cache_config.enable_extensible_kv_cache = False
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    assert get_compression_scheduler(config) is CompressionScheduler
    config.scheduler_config.scheduler_cls = CompressionScheduler
    assert get_compression_scheduler(config) is CompressionScheduler
    config.scheduler_config.scheduler_cls = Scheduler
    with pytest.raises(ValueError, match="requires CompressionScheduler"):
        get_compression_scheduler(config)


def test_worker_binds_full_attention_and_detects_local_mask_specs(monkeypatch):
    from dataclasses import replace

    from vllm.v1.attention.backends import flash_attn as fa

    monkeypatch.setattr(fa, "get_flash_attn_version", lambda **_: 3)
    impl = fa.FlashAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=0.25,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    layer = SimpleNamespace(
        impl=impl, kv_cache=torch.zeros(4, 2, 16, 16, dtype=torch.float16)
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    full = KVCacheGroupSpec(["attn"], spec)
    ssm = KVCacheGroupSpec(
        ["ssm"], MambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float32,))
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(skip_tokenizer_init=True, max_model_len=128),
        kv_cache_config=KVCacheConfig(4, [], [ssm, full]),
        compilation_config=SimpleNamespace(static_forward_context={"attn": layer}),
        device=torch.device("cpu"),
    )
    stub = SimpleNamespace(model_runner=runner)
    config = {"policy": "vllm.v1.kv_compression.policy.KVCompressionPolicy"}
    assert worker.initialize_worker(stub, config) == {1: 16}
    assert runner.kv_compression.layers == [(1, layer)]
    # A disabled hybrid allocator can represent a local mask as a FullAttentionSpec.
    for local in (
        replace(spec, sliding_window=16),
        replace(spec, attention_chunk_size=16),
    ):
        runner.kv_cache_config = KVCacheConfig(
            4, [], [KVCacheGroupSpec(["attn"], local)]
        )
        with pytest.raises(ValueError, match="unsupported compression cache spec"):
            worker.initialize_worker(stub, config)


def request(req_id, ids, key="agent", salt=None):
    sp = SamplingParams(max_tokens=32, extra_args={"kv_session": key})
    return Request(req_id, ids, sp, None, cache_salt=salt)


def schedule_new(cache, *requests):
    new = [SimpleNamespace(req_id=r.request_id) for r in requests]
    cache.after_schedule(
        SimpleNamespace(scheduled_new_reqs=new), {r.request_id: r for r in requests}
    )


@pytest.fixture
def engine(monkeypatch):
    # Seven usable pages across both groups (block 0 is the null block).
    full = FullAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    recurrent = MambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float32,))
    groups = [KVCacheGroupSpec(["attn"], full), KVCacheGroupSpec(["ssm"], recurrent)]
    manager = SessionCacheManager(
        KVCacheConfig(8, [], groups), 64, 64, 2, enable_caching=False
    )
    recurrent_manager = manager.coordinator.single_type_managers[1]
    adapter, kv = bind_cpu_worker(manager, monkeypatch)
    assert manager.managers[1] is recurrent_manager
    assert manager.managers[0].block_pool is recurrent_manager.block_pool
    a = request("A", [1, 2])
    manager.allocate_slots(a, 10)
    schedule_new(manager, a)
    a.append_output_token_ids(list(range(3, 12)))
    a.num_computed_tokens = 10  # token 11 sampled, no KV yet
    old_pages, recurrent_pages = manager.get_blocks("A").get_block_ids()
    for pos in range(10):
        kv[:, old_pages[pos // 2], pos % 2] = float(pos + 1)
    a.status = RequestStatus.FINISHED_STOPPED
    manager.finish(a)
    manager.free(a)
    return manager, adapter, kv, old_pages, recurrent_pages


def test_another_request_uses_returned_pages_then_only_suffix_is_allocated(engine):
    manager, adapter, kv, original, recurrent_pages = engine
    assert manager.block_pool.get_num_free_blocks() == 4
    b = request("B", [10] * 5, key=None)
    manager.allocate_slots(b, 5)
    b_attn, b_ssm = manager.get_blocks("B").get_block_ids()
    assert set(original[2:]) <= set(b_attn + b_ssm)
    kv[:, b_attn + b_ssm] = -1
    manager.free(b)
    a = request("A2", list(range(1, 14)))
    hits, seen, boundary = manager.get_computed_blocks(a)
    assert seen == 10 and hits is manager.empty_kv_cache_blocks and boundary == 0
    manager.allocate_slots(
        a, a.num_tokens - seen, seen, hits, full_sequence_must_fit=True
    )
    schedule_new(manager, a)
    new, ssm = manager.get_blocks("A2").get_block_ids()
    assert new[:2] == original[:2] and ssm == recurrent_pages
    assert len(new) == 3  # 3 survivors + 3 suffix tokens, not 13 logical tokens
    assert kv[0, new[0], :, 0, 0].tolist() == [1, 2]
    assert kv[0, new[1], 0, 0, 0] == 10
    assert adapter.active["A2"].evicted == 7
    # A native preemption rebuilds the logical prefix with fresh policy state.
    manager.reset_active(a)
    manager.free(a)
    assert adapter.active["A2"].evicted == 0
    assert adapter.active["A2"].protected == 2
    assert not manager.managers[0].num_evicted_tokens
    a.status = RequestStatus.FINISHED_ABORTED
    manager.finish(a)
    assert not manager.idle and not adapter.active and not adapter.parked


@pytest.mark.parametrize("cap, reason", [(12, "capacity"), (32, "pool_pressure")])
def test_turn_budget_reclaims_only_when_exact_suffix_needs_space(
    monkeypatch, cap, reason
):
    from vllm.v1.kv_compression.methods.pacekv import PaceKVPolicy

    spec = FullAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    cache = SessionCacheManager(
        KVCacheConfig(4, [], [KVCacheGroupSpec(["attn"], spec)]),
        32,
        4,
        4,
        enable_caching=False,
    )

    def factory():
        return PaceKVPolicy(
            tokenizer=None,
            num_layers=1,
            device="cpu",
            history_blocks=2,
            recent_turns=1,
            capacity=cap,
            watermark_ratio=None,
            ranking="recency",
        )

    adapter, kv = bind_cpu_worker(cache, monkeypatch, factory=factory)
    a = request("a", list(range(12)))
    a.sampling_params.extra_args["kv_prompt_spans"] = [[12, "nonfixed", 1]]
    assert cache.allocate_slots(a, 12) is not None
    schedule_new(cache, a)
    state = adapter.active["a"]
    state.policy.append(0, a.prompt_token_ids, 0)
    blocks = cache.get_blocks("a").get_block_ids()
    for pos in range(12):
        kv[:, blocks[0][pos // 4], pos % 4] = pos
    a.append_output_token_ids([12])
    a.num_computed_tokens = 12
    a.status = RequestStatus.FINISHED_STOPPED
    cache.finish(a)
    cache.free(a)
    assert state.policy.events[-1]["excess"] == 0
    assert state.evicted == 0  # recent turn stays intact until space is needed

    b = request("b", list(range(14)))
    b.sampling_params.extra_args["kv_prompt_spans"] = [
        [12, "nonfixed", 1],
        [14, "nonfixed", 1],
    ]
    hit, seen, _ = cache.get_computed_blocks(b)
    assert seen == 12
    limit = cache.forward_limit(b)
    assert cache.allocate_slots(b, 2, seen, hit) is not None
    schedule_new(cache, b)
    assert adapter.active["b"] is state and state.evicted == 4
    assert state.policy.events[-1]["reason"] == reason
    assert state.policy.events[-1]["freed_pages"] == 1
    assert limit.next_event == seen + cap - 8
    assert state.policy.positions == list(range(4, 12))
    blocks = cache.get_blocks("b").get_block_ids()
    assert kv[0, blocks[0][:2]].flatten().tolist() == list(range(4, 12))
    if reason == "pool_pressure":
        # A later forward also exhausts the shared pool while the request is live.
        b.num_computed_tokens = 14
        state.policy.append(12, [12, 13], 0)
        assert cache.allocate_slots(b, 4) is not None
        assert state.policy.events[-1]["reason"] == "pool_pressure"
        assert state.evicted == 6 and cache.num_evicted_tokens["b"] == 6
        assert state.policy.positions == list(range(6, 14))


def test_prefix_misses_failed_admission_and_pressure_release(engine):
    manager, adapter, _, _, _ = engine
    ids = list(range(1, 13))
    for r in (
        request("edit", [99, *ids[1:]]),
        request("short", ids[:10]),
        request("salt", ids, salt="other"),
        request("branch", ids, key="other"),
    ):
        assert manager.get_computed_blocks(r)[1] == 0
    waiting = request("waiting", ids)
    assert manager.get_computed_blocks(waiting)[1] == 10
    # A second branch cannot claim the same physical pages concurrently.
    assert manager.get_computed_blocks(request("fork", ids))[1] == 0
    schedule_new(manager)  # no token budget / insufficient capacity
    assert not manager.claimed and not manager.managers[0].num_evicted_tokens
    assert all(waiting.request_id not in m.num_cached_block for m in manager.managers)
    assert len(manager.idle) == len(adapter.parked) == 1
    big = request("big", [7] * 12, key=None)
    assert manager.allocate_slots(big, 12, full_sequence_must_fit=True) is not None
    assert not manager.idle and not adapter.parked
    assert manager.block_pool.get_num_free_blocks() == 0
    assert manager.get_computed_blocks(waiting)[1] == 0


def test_bounded_prefix_lookup_does_not_claim_an_out_of_range_snapshot(engine):
    manager, adapter, _, _, _ = engine
    continuation = request("bounded", list(range(1, 13)))
    blocks, seen, boundary = manager.get_computed_blocks(
        continuation, max_cache_hit_length=9
    )
    assert blocks is manager.empty_kv_cache_blocks and (seen, boundary) == (0, 0)
    assert len(manager.idle) == len(adapter.parked) == 1
    assert not manager.claimed
    blocks, seen, boundary = manager.get_computed_blocks(
        continuation, max_cache_hit_length=10
    )
    assert blocks is manager.empty_kv_cache_blocks and (seen, boundary) == (10, 0)
    assert not manager.idle and continuation.request_id in manager.claimed


def test_changed_protected_prefix_rebuilds_from_full_prompt(engine):
    manager, adapter, _, _, _ = engine
    r = request("new-boundary", list(range(1, 12)))
    r.sampling_params.extra_args["kv_protected_tokens"] = 5
    manager.protected_tokens = 4  # server cap applies to explicit requests too
    assert manager.idle[None, "agent"].protected == 2
    assert manager.get_computed_blocks(r)[1] == 0
    assert manager.allocate_slots(r, r.num_prompt_tokens) is not None
    schedule_new(manager, r)
    assert adapter.active[r.request_id].protected == 4
    assert adapter.active[r.request_id].evicted == 0


def test_rewritten_tool_turn_rebuilds_with_rendered_instruction_boundary(engine):
    manager, adapter, _, _, _ = engine
    req = request("replay", [1, 9, 8, 7, 6])
    req.sampling_params.extra_args["kv_prompt_spans"] = [
        [1, "fixed", 0],
        [5, "nonfixed", 1],
    ]
    assert manager.get_computed_blocks(req)[1] == 0
    assert manager.allocate_slots(req, req.num_prompt_tokens) is not None
    schedule_new(manager, req)
    assert adapter.active[req.request_id].protected == 1
    assert adapter.active[req.request_id].evicted == 0


@pytest.mark.parametrize("sync_fails", [False, True])
def test_failed_copy_discards_snapshot_only_after_device_ack(
    engine, monkeypatch, sync_fails
):
    manager, adapter, kv, _, _ = engine
    r = request("A3", list(range(1, 14)))
    hit, seen, _ = manager.get_computed_blocks(r)
    manager.allocate_slots(r, 3, seen, hit)
    schedule_new(manager, r)
    r.num_computed_tokens = 13
    r.status = RequestStatus.FINISHED_STOPPED
    owned = manager.get_blocks("A3").get_block_ids()
    free = manager.block_pool.get_num_free_blocks()

    def fail(*args):
        kv[:, owned[0][0]] = -2  # Simulate a partially written layer.
        raise RuntimeError("copy failed")

    def synchronize(_):
        assert manager.block_pool.get_num_free_blocks() == free
        if sync_fails:
            raise RuntimeError("device synchronization failed")

    monkeypatch.setattr(worker, "compact_layer", fail)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    if sync_fails:
        with pytest.raises(RuntimeError, match="device synchronization failed"):
            manager.finish(r)
        assert "A3" in manager.active and "A3" in adapter.active
        assert manager.get_blocks("A3").get_block_ids() == owned
        assert manager.block_pool.get_num_free_blocks() == free
    else:
        manager.finish(r)
        manager.free(r)
        assert not manager.active and not adapter.active
        assert manager.block_pool.get_num_free_blocks() == 7
        assert manager.get_computed_blocks(request("retry", list(range(1, 16))))[1] == 0
    assert not manager.idle and not adapter.parked


@pytest.fixture
def native_scheduler(engine, model_config, request, monkeypatch):
    fixture_manager, _, _, _, _ = engine
    fixture_manager.evict_oldest()
    config = VllmConfig(model_config=model_config, device_config=DeviceConfig("cpu"))
    config.cache_config.enable_prefix_caching = False
    config.cache_config.num_gpu_blocks = 8
    config.scheduler_config.long_prefill_token_threshold = 2
    config.scheduler_config.enable_chunked_prefill = True
    config.scheduler_config.max_num_scheduled_tokens = getattr(request, "param", 4)
    scheduler = CompressionScheduler(
        config,
        fixture_manager.kv_cache_config,
        structured_output_manager=StructuredOutputManager(config),
        block_size=64,
        hash_block_size=2,
        log_stats=False,
    )
    cache = scheduler.kv_cache_manager
    adapter, _ = bind_cpu_worker(cache, monkeypatch, protected_tokens=2)
    return scheduler, adapter


@pytest.mark.parametrize("native_scheduler", [2], indirect=True)
def test_native_schedule_to_stop_to_chunked_continuation(native_scheduler):
    scheduler, adapter = native_scheduler
    cache = scheduler.kv_cache_manager
    a = request("first", [1, 2, 3, 4, 5])
    a.max_tokens = 3
    scheduler.add_request(a)

    def step(req_id, expected_count, sampled):
        batch = scheduler.schedule()
        assert batch.num_scheduled_tokens == {req_id: expected_count}
        scheduler.update_from_output(
            batch,
            ModelRunnerOutput(
                req_ids=[req_id],
                sampled_token_ids=[sampled],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        return batch

    step("first", 2, [])
    step("first", 2, [])
    step("first", 1, [6])
    step("first", 1, [7])
    step("first", 1, [8])  # 7 computed, last sample still has no KV
    assert a.request_id not in scheduler.requests
    assert cache.idle[None, "agent"].retained == 3
    b = request("second", list(range(1, 11)))
    scheduler.add_request(b)
    first_suffix = step("second", 2, [])
    start = first_suffix.scheduled_new_reqs[0].num_computed_tokens
    assert start == 7
    assert b.prefill_stats.num_cached_tokens == 7
    from vllm.v1.kv_compression.worker import resident_slot_mappings

    positions = torch.arange(start, start + first_suffix.num_scheduled_tokens["second"])
    batch = SimpleNamespace(
        req_ids=["second"],
        num_reqs=1,
        num_tokens_after_padding=2,
        query_start_loc_np=[0, 2],
        positions=positions,
    )
    full_pages, recurrent_pages = cache.get_blocks("second").get_block_ids()
    slots = resident_slot_mappings(
        batch,
        [torch.tensor([full_pages]), torch.tensor([recurrent_pages])],
        {0: 2},
        [adapter.active["second"].evicted],
        torch.empty(2, 2, dtype=torch.long),
    )
    assert positions.tolist() == [7, 8]
    assert slots[0].tolist() == [full_pages[1] * 2 + 1, full_pages[2] * 2]
    assert slots[1].tolist() == [-1, -1]
    step("second", 1, [11])
    scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)
    assert cache.block_pool.get_num_free_blocks() == 7 and not cache.active


@pytest.mark.parametrize(
    "fail_copy,fail_sync", [(False, False), (True, False), (True, True)]
)
def test_active_page_ownership_and_failure_isolation(
    native_scheduler, monkeypatch, fail_copy, fail_sync
):
    from vllm.v1.engine import FinishReason

    scheduler, adapter = native_scheduler
    cache = scheduler.kv_cache_manager
    ids = ["A", "B"]
    for name in ids:
        scheduler.add_request(request(name, [10, 11, 12, 13], key=name))
    output = ModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=[[], []],
    )
    scheduler.update_from_output(scheduler.schedule(), output)
    batch = scheduler.schedule()
    assert batch.num_scheduled_tokens == {"A": 2, "B": 2}

    blocks = {name: cache.get_blocks(name).get_block_ids() for name in ids}
    # A frees a whole page, B loses one slot without freeing a page.
    adapter.active["A"].pending_keep = torch.tensor([[0, 1]])
    adapter.active["B"].pending_keep = torch.tensor([[0, 1, 3]])
    before = cache.block_pool.get_num_free_blocks()
    original_copy = worker.compact_layer

    def copy(kv, pages, indices, protected):
        if fail_copy and pages.tolist() == blocks["A"][0]:
            kv[:, pages[0]] = -1
            raise RuntimeError("partial GPU writes")
        original_copy(kv, pages, indices, protected)

    def synchronize(_):
        assert cache.block_pool.get_num_free_blocks() == before
        if fail_sync:
            raise RuntimeError("synchronization failed")

    monkeypatch.setattr(worker, "compact_layer", copy)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    output.sampled_token_ids = [[14], [15]]
    output.kv_compression_req_ids = ids
    if fail_sync:
        with pytest.raises(RuntimeError, match="synchronization failed"):
            scheduler.update_from_output(batch, output)
        assert cache.block_pool.get_num_free_blocks() == before
        for name in ids:
            assert cache.get_blocks(name).get_block_ids() == blocks[name]
        return

    results = scheduler.update_from_output(batch, output)[0].outputs
    assert cache.get_blocks("B").get_block_ids() == blocks["B"]
    assert adapter.active["B"].evicted == cache.num_evicted_tokens["B"] == 1
    if fail_copy:
        assert {r.request_id: r.finish_reason for r in results} == {
            "A": FinishReason.ERROR,
            "B": None,
        }
        assert "A" not in adapter.active and "A" not in scheduler.requests
        assert cache.block_pool.get_num_free_blocks() == before + 3
    else:
        assert cache.block_pool.get_num_free_blocks() == before + 1
        assert cache.get_blocks("A").get_block_ids()[0] == blocks["A"][0][:1]
        assert adapter.active["A"].evicted == 2

    # Preemption after a live compaction replays the transcript without stale offsets.
    b = scheduler.requests["B"]
    scheduler.running.remove(b)
    scheduler._preempt_request(b, 0.0)
    assert "B" not in cache.num_evicted_tokens and adapter.active["B"].evicted == 0
    assert b.num_computed_tokens == 0 and not cache.idle


def test_flash_forward_observer_selects_correct_request_query_and_lse(monkeypatch):
    from functools import partial

    from vllm.v1.attention.backends import fa_utils
    from vllm.v1.attention.backends import flash_attn as fa
    from vllm.v1.kv_compression.policy import KVCompressionPolicy

    # Replace only the CUDA call. Exercise the real FlashAttention forward and
    # runner-side slicing with a two-token prefill ahead of an action query.
    monkeypatch.setattr(fa, "get_flash_attn_version", lambda **_: 3)
    impl = fa.FlashAttentionImpl(
        num_heads=2,
        head_size=2,
        scale=0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    meta = fa.FlashAttentionMetadata(
        num_actual_tokens=3,
        causal=True,
        query_start_loc=torch.tensor([0, 2, 3]),
        max_query_len=2,
        seq_lens=torch.tensor([2, 3]),
        max_seq_len=3,
        block_table=torch.tensor([[1, 0], [3, 2]]),
        slot_mapping=torch.tensor([2, 3, 6]),
        scheduler_metadata=None,
        max_num_splits=0,
    )
    layer = torch.nn.Module()
    for name in ("q", "k", "v"):
        layer.register_buffer(f"_{name}_scale", torch.ones(1))
        setattr(layer, f"_{name}_scale_float", 1.0)
    query = torch.arange(12).reshape(3, 2, 2).float()
    kv = torch.zeros(4, 1, 2, 4)
    output = torch.empty_like(query)
    lse = torch.arange(6).reshape(2, 3).float()
    flags = []

    def flash(**kw):
        flags.append("return_softmax_lse" in kw)
        return (output, lse) if kw.get("return_softmax_lse") else output

    monkeypatch.setattr(fa, "_FA4_DENSE_ATTENTION_KERNEL", flash)
    monkeypatch.setattr(fa_utils, "flash_attn_varlen_func", flash, raising=False)
    adapter = worker.CompressionRunner.__new__(worker.CompressionRunner)

    class CapturePolicy(KVCompressionPolicy):
        def observe(self, index, item):
            self.observed = index, item

    policy = CapturePolicy(tokenizer=None, num_layers=1, device=torch.device("cpu"))
    adapter.query_rows = [(SimpleNamespace(policy=policy), 1, 2, 3)]
    for hook in (None, partial(adapter.observe, 0)):
        impl.kv_query_observer = hook
        assert impl.forward(layer, query, None, None, kv, meta, output) is output
    assert flags == [False, True]
    index, observed = policy.observed
    assert index == 0 and observed.length == 3
    assert (
        observed.cache.untyped_storage().data_ptr() == kv.untyped_storage().data_ptr()
    )
    assert observed.block_table.tolist() == [3, 2]
    torch.testing.assert_close(observed.query, query[2])
    torch.testing.assert_close(observed.logsumexp, lse[:, 2])


def test_event_log_records_session_lifecycle_and_kv_overhead(tmp_path, monkeypatch):
    import json

    log_path = tmp_path / "kv-events.jsonl"
    monkeypatch.setenv("VLLM_KV_COMPRESSION_EVENT_LOG", str(log_path))
    full = FullAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    recurrent = MambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float32,))
    groups = [KVCacheGroupSpec(["attn"], full), KVCacheGroupSpec(["ssm"], recurrent)]
    manager = SessionCacheManager(
        KVCacheConfig(8, [], groups), 64, 64, 2, enable_caching=False
    )
    bind_cpu_worker(manager, monkeypatch)

    a = request("A", [1, 2], key="trial-1")
    manager.allocate_slots(a, 10)
    schedule_new(manager, a)
    a.append_output_token_ids(list(range(3, 12)))
    a.num_computed_tokens = 10
    a.status = RequestStatus.FINISHED_STOPPED
    manager.finish(a)
    manager.free(a)

    a2 = request("A2", list(range(1, 14)), key="trial-1")
    _, seen, _ = manager.get_computed_blocks(a2)
    assert seen == 10
    manager.allocate_slots(a2, 3)
    schedule_new(manager, a2)
    a2.num_computed_tokens = 13
    a2.status = RequestStatus.FINISHED_STOPPED
    manager.finish(a2)
    manager.free(a2)

    anon = request("B", [9, 9, 9], key=None)
    manager.allocate_slots(anon, 3)
    schedule_new(manager, anon)
    anon.num_computed_tokens = 3
    anon.status = RequestStatus.FINISHED_STOPPED
    manager.finish(anon)
    manager.free(anon)

    manager.event_log.close()
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    by_event = [(r["event"], r.get("req_id"), r.get("session_id")) for r in records]
    assert ("start", "A", "trial-1") in by_event
    assert ("turn_end", "A", "trial-1") in by_event
    assert ("start", "A2", "trial-1") in by_event
    assert ("turn_end", "A2", "trial-1") in by_event
    assert ("turn_end", "B", None) in by_event

    a2_start = next(
        r for r in records if r["event"] == "start" and r["req_id"] == "A2"
    )
    assert a2_start["cause"] == "resume"
    assert a2_start["reused_tokens"] == 10 and a2_start["prefill_tokens"] == 3
    a_end = next(r for r in records if r["event"] == "turn_end" and r["req_id"] == "A")
    assert a_end["status"] == "parked" and a_end["freed_pages"] == 3
    assert a_end["full_bytes"] > a_end["full_bytes_after"] > 0
    b_end = next(r for r in records if r["event"] == "turn_end" and r["req_id"] == "B")
    assert b_end["status"] == "discarded" and b_end["full_bytes"] > 0


def test_compression_scheduler_allows_tp_and_dp_and_rejects_pp(
    monkeypatch, model_config
):
    from vllm.platforms import current_platform

    config = VllmConfig(model_config=model_config, device_config=DeviceConfig("cpu"))
    config.additional_config = {"kv_compression": {"policy": "example.KeepLast"}}
    config.scheduler_config.async_scheduling = False
    config.cache_config.enable_prefix_caching = False
    config.cache_config.enable_extensible_kv_cache = False
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)

    config.parallel_config.tensor_parallel_size = 4
    config.parallel_config.data_parallel_size = 2
    config.parallel_config.pipeline_parallel_size = 1
    assert get_compression_scheduler(config) is CompressionScheduler

    config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="PP=1"):
        get_compression_scheduler(config)
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.enable_batch_sharded_sampling = True
    with pytest.raises(ValueError, match="batch-sharded sampling"):
        get_compression_scheduler(config)


def test_multi_tp_worker_rpc_aggregates_bytes_and_rolls_back_partial_park(
    tmp_path, monkeypatch
):
    import json

    log_path = tmp_path / "kv-events.jsonl"
    full = FullAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    recurrent = MambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float32,))
    groups = [KVCacheGroupSpec(["attn"], full), KVCacheGroupSpec(["ssm"], recurrent)]
    manager = SessionCacheManager(
        KVCacheConfig(16, [], groups), 64, 64, 2, enable_caching=False
    )
    discarded_handles = []
    fail_rank1_park = False

    def rpc(method, args):
        if method is worker.initialize_worker:
            return [{0: 2}, {0: 2}]
        if method is worker.start_session:
            return [None, None]
        if method is worker.park_session:
            req_id, handle, seen, _ = args
            m = {
                "occupied_pages": [5, 1],
                "occupied_pages_after": [2, 1],
                "freed_pages": 3,
                "released_pages": 3,
                "full_bytes": 160,
                "full_bytes_after": 64,
                "recurrent_bytes": 32,
                "turn_peak_resident": 10,
                "peak_resident": 10,
                "turn_peak_full_bytes": 160,
                "peak_full_bytes": 160,
                "peak_recurrent_bytes": 32,
                "peak_total_bytes": 192,
                "kv_trace": [[10, 10, 160, 32]],
                "policy": {},
            }
            if fail_rank1_park:
                return [(10, 3, {}, None, m), None]
            return [(10, 3, {}, None, m), (10, 3, {}, None, dict(m))]
        if method is worker.discard_parked:
            discarded_handles.append(args[0])
            return [None, None]
        return [None, None]

    manager.bind(
        rpc,
        {"policy": "example.KeepLast", "event_log": str(log_path)},
        dp_rank=1,
        dp_size=2,
    )
    assert manager.event_log.path == tmp_path / "kv-events.dp1.jsonl"

    a = request("A", [1, 2], key="tp-sess")
    manager.allocate_slots(a, 10)
    schedule_new(manager, a)
    a.append_output_token_ids(list(range(3, 12)))
    a.num_computed_tokens = 10
    a.status = RequestStatus.FINISHED_STOPPED
    manager.finish(a)
    manager.free(a)

    # Partial failure across TP ranks must roll back the parked handle on rank 0.
    fail_rank1_park = True
    b = request("B", [1, 2], key="tp-fail")
    manager.allocate_slots(b, 10)
    schedule_new(manager, b)
    b.append_output_token_ids(list(range(3, 12)))
    b.num_computed_tokens = 10
    b.status = RequestStatus.FINISHED_STOPPED
    manager.finish(b)
    manager.free(b)

    manager.event_log.close()
    assert len(discarded_handles) == 1
    records = [
        json.loads(line)
        for line in (tmp_path / "kv-events.dp1.jsonl").read_text().splitlines()
    ]
    a_end = next(r for r in records if r["event"] == "turn_end" and r["req_id"] == "A")
    assert a_end["dp_rank"] == 1 and a_end["status"] == "parked"
    assert a_end["full_bytes"] == 320 and a_end["full_bytes_after"] == 128
    assert a_end["recurrent_bytes"] == 64 and a_end["peak_total_bytes"] == 384
    assert a_end["kv_trace"] == [[10, 10, 320, 64]]
    b_end = next(r for r in records if r["event"] == "turn_end" and r["req_id"] == "B")
    assert b_end["status"] == "park_failed"
