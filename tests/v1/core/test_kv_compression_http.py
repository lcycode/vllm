# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay native HTTP tool turns with real rendering, scheduling and CPU pages."""

import asyncio
import json

import httpx
import pytest
import torch
from openai import AsyncOpenAI
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config

from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.api_server.app_state import init_app_state
from vllm.entrypoints.launchers.app import build_app
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.platforms import current_platform
from vllm.renderers import renderer_from_config
from vllm.sampling_params import RequestOutputKind
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.kv_compression.scheduler import CompressionScheduler, session_key
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager

from .kv_compression_utils import bind_cpu_worker

TOOL = {
    "name": "read_status",
    "description": "Read status",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    },
}
TOOL_TEXT = (
    "<tool_call>\n<function=read_status>\n"
    "<parameter=path>tests</parameter>\n</function>\n</tool_call>"
)
TEMPLATE = (
    "{% for m in messages %}{{ m.role }}:"
    "{% if m.tool_calls %}<think></think>{% for call in m.tool_calls %}"
    "<tool_call>\n<function={{ call.function.name }}>\n"
    "<parameter=path>{{ call.function.arguments.path }}</parameter>\n"
    "</function>\n</tool_call>"
    "{% endfor %}{% else %}{% if m.role == 'assistant' %}<think></think>{% endif %}"
    "{{ m.content or '' }}{% endif %}{{ '\\n' }}{% endfor %}"
    "{% if add_generation_prompt %}assistant:<think>{% endif %}"
)


class ScriptedEngine:
    """Replace model sampling with known token IDs, keeping the native scheduler."""

    errored = False
    io_processor = None

    def __init__(self, config, monkeypatch):
        self.vllm_config = config
        self.model_config = config.model_config
        self.renderer = renderer_from_config(config)
        self.input_processor = InputProcessor(config, self.renderer)
        spec = FullAttentionSpec(
            block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        pages = KVCacheConfig(64, [], [KVCacheGroupSpec(["attn"], spec)])
        compression = config.additional_config.get("kv_compression")
        scheduler_cls = CompressionScheduler if compression else Scheduler
        self.scheduler = scheduler_cls(
            config,
            pages,
            StructuredOutputManager(config),
            block_size=8,
            log_stats=False,
        )
        factory = None
        if compression and compression["policy"] == "pacekv":
            from vllm.v1.kv_compression.methods.pacekv import PaceKVPolicy

            options = config.additional_config["kv_compression"]["options"]
            factory = lambda: PaceKVPolicy(
                tokenizer=self.renderer.get_tokenizer(),
                num_layers=1,
                device="cpu",
                **options,
            )
        self.adapter = None
        if compression:
            self.adapter, _ = bind_cpu_worker(
                self.scheduler.kv_cache_manager,
                monkeypatch,
                protected_tokens=2,
                factory=factory,
            )
        self.forwarded = []
        self.peak_evicted = {}
        self.cache_hits = {}
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder(EngineCoreRequest)
        self.requests = []

    async def is_tracing_enabled(self):
        return False

    def check_admission(self, n=1, request_id=None):
        pass

    def get_kv_event_sources(self):
        return {}

    async def get_weight_version(self):
        return "default"

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        # The asynchronous engine consumes a stream in a different task from
        # the HTTP route. Interleave requests before reading the context.
        await asyncio.sleep(0)
        core = self.input_processor.process_inputs(
            request_id, prompt, sampling_params, ("generate",)
        )
        # AsyncLLM applies request-local parser state after input processing.
        for name in ("reasoning_ended", "reasoning_parser_kwargs"):
            if kwargs.get(name) is not None:
                setattr(core, name, kwargs[name])
        request = Request.from_engine_core_request(
            self.decoder.decode(self.encoder.encode(_with_packed_prompt(core))),
            block_hasher=None,
        )
        if request.use_structured_output:
            self.scheduler.structured_output_manager.grammar_init(request)
            # The real engine input thread compiles asynchronously; wait on its
            # public readiness condition before this single-request replay.
            async with asyncio.timeout(30):
                while not request.structured_output_request.is_grammar_ready:
                    await asyncio.sleep(0)
            grammar = request.structured_output_request.grammar
            if isinstance(grammar, Exception):
                raise grammar
        self.scheduler.add_request(request)
        tokenizer = self.renderer.get_tokenizer()
        ids = core.prompt_token_ids
        prompt_text = tokenizer.decode(ids)
        text = "</think>" + (
            "all green"
            if "tool:green" in prompt_text or "plain turn" in prompt_text
            else TOOL_TEXT
        )
        output_ids = tokenizer.encode(text, add_special_tokens=False)
        samples = iter([*output_ids, tokenizer.eos_token_id])
        while not request.is_finished():
            batch = self.scheduler.schedule()
            if request.prefill_stats is not None:
                self.cache_hits[request_id] = request.prefill_stats.num_cached_tokens
            n = batch.num_scheduled_tokens[request_id]
            end = request.num_computed_tokens
            state = self.adapter.active.get(request_id) if self.adapter else None
            if state and getattr(state.policy, "tracks_forward", False):
                state.policy.append(
                    end - n,
                    request.all_token_ids[end - n : end],
                    state.protected,
                    end > len(ids),
                )
                self.forwarded.append((request_id, end, n))
                self.peak_evicted[request_id] = max(
                    self.peak_evicted.get(request_id, 0), state.evicted
                )
            tokens = [next(samples)] if end >= len(ids) else []
            self.scheduler.update_from_output(
                batch,
                ModelRunnerOutput(
                    req_ids=[request_id],
                    sampled_token_ids=[tokens],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                ),
            )
        assert request.is_finished()
        self.requests.append(request)
        pieces = [(text, output_ids)]
        if sampling_params.output_kind == RequestOutputKind.DELTA:
            pieces = [(tokenizer.decode([token]), [token]) for token in output_ids]
            pieces.append(("", [tokenizer.eos_token_id]))
        for i, (piece, token_ids) in enumerate(pieces):
            finished = i == len(pieces) - 1
            yield RequestOutput(
                request_id,
                None,
                ids,
                None,
                [
                    CompletionOutput(
                        0,
                        piece,
                        token_ids,
                        None,
                        None,
                        finish_reason="stop" if finished else None,
                    )
                ],
                finished=finished,
                num_cached_tokens=self.cache_hits[request_id],
            )


@pytest.fixture
def http_server(tmp_path, monkeypatch, request):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm-cache"))
    # A source-only checkout has no installed platform metadata for CLI defaults.
    if not current_platform.device_type:
        monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", "1")
    markers = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["<eos>", *markers]
    raw = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<eos>",
        additional_special_tokens=markers,
        chat_template=TEMPLATE,
    )
    tokenizer.save_pretrained(tmp_path)
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=512,
        eos_token_id=tokenizer.eos_token_id,
    ).save_pretrained(tmp_path)
    model = ModelConfig(model=str(tmp_path), dtype="float32", enforce_eager=True)
    config = VllmConfig(model_config=model, device_config=DeviceConfig("cpu"))
    config.cache_config.enable_prefix_caching = False
    config.cache_config.enable_extensible_kv_cache = False
    config.cache_config.num_gpu_blocks = 64
    config.scheduler_config.async_scheduling = False
    config.structured_outputs_config.reasoning_parser = "qwen3"
    config.additional_config = {
        "kv_compression": {
            "policy": "vllm.v1.kv_compression.policy.KVCompressionPolicy"
        }
    }
    if getattr(request, "param", None) == "progressive":
        config.additional_config = {
            "kv_compression": {
                "policy": "pacekv",
                "options": dict(
                    warmup=0,
                    initial_watermark=40,
                    capacity=384,
                    growth=0,
                    headroom=16,
                    window=0,
                    ranking="recency",
                    fixed_ratio=0.8,
                ),
            }
        }
    if getattr(request, "param", None) == "turn_budget":
        config.additional_config = {
            "kv_compression": {
                "policy": "pacekv",
                "options": {
                    "observation_window": 8,
                    "capacity": 384,
                    "ranking": "recency",
                },
            }
        }
    if getattr(request, "param", None) == "disabled":
        config.additional_config = {}
    engine = ScriptedEngine(config, monkeypatch)
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        [
            "--model",
            str(tmp_path),
            "--served-model-name",
            "agent",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--structured-outputs-config",
            '{"reasoning_parser":"qwen3"}',
        ]
    )
    app = build_app(args, ("generate",), model)
    return app, engine, args


async def replay_responses(client, name, *, match=True, store=True, carry_call=True):
    user = {"role": "user", "content": f"check {name}"}
    opts = {
        "model": "agent",
        "tools": [{"type": "function", **TOOL}],
        "store": True,
        "extra_body": {"vllm_xargs": {"kv_session": name}},
    }
    first_body = {"vllm_xargs": {"kv_session": name, "kv_protected_tokens": 1}}
    stream = await client.responses.create(
        input=[user], stream=True, **{**opts, "extra_body": first_body}
    )
    async with stream:
        events = [event async for event in stream]
    assert events[-1].type == "response.completed"
    (call,) = [
        event.item
        for event in events
        if event.type == "response.output_item.done"
        and event.item.type == "function_call"
    ]
    assert call.name == TOOL["name"] and json.loads(call.arguments) == {"path": "tests"}
    tool_result = {
        "type": "function_call_output",
        "call_id": call.call_id,
        "output": "green",
    }
    if match:
        # Callers can retain their function-call item alongside tool output.
        # v0.34's stored non-Harmony history restores text but omits calls;
        # the dedicated history-gap test below exercises that native limitation.
        continuation = {
            "input": [*([call.to_dict()] if carry_call else []), tool_result],
            "previous_response_id": events[-1].response.id,
        }
    else:
        # A valid stateless tool exchange with rewritten history must cold-start.
        continuation = {
            "input": [
                {**user, "content": "rewritten task"},
                call.to_dict(),
                tool_result,
            ]
        }
    second = await client.responses.create(**continuation, **{**opts, "store": store})
    assert second.output_text == "all green"


async def replay_chat(
    client, session=None, observation="green", markers=None, next_markers=None
):
    user = {
        "role": "user",
        "content": "check session" if session else "check anonymous",
    }
    opts = {
        "model": "agent",
        "tools": [{"type": "function", "function": {**TOOL, "strict": True}}],
    }
    session_args = {"kv_session": session} if session else {}
    first_args = {**session_args, "kv_protected_tokens": 0}
    if markers:
        first_args["kv_markers"] = markers
    async with client.beta.chat.completions.stream(
        messages=[user], extra_body={"vllm_xargs": first_args}, **opts
    ) as stream:
        completion = await stream.get_final_completion()
    (call,) = completion.choices[0].message.tool_calls
    assert call.function.name == TOOL["name"]
    assert json.loads(call.function.arguments) == {"path": "tests"}
    second_args = {"kv_markers": next_markers or markers} if markers else {}
    second = await client.chat.completions.create(
        messages=[
            user,
            {"role": "assistant", "tool_calls": [call.to_dict()]},
            {"role": "tool", "tool_call_id": call.id, "content": observation},
        ],
        extra_body={"vllm_xargs": {**session_args, **second_args}},
        **opts,
    )
    assert second.choices[0].message.content == "all green"


async def replay_messages(http):
    user = {"role": "user", "content": "check status"}
    opts = {
        "model": "agent",
        "max_tokens": 128,
        "tools": [
            {
                "name": TOOL["name"],
                "description": TOOL["description"],
                "input_schema": TOOL["parameters"],
            }
        ],
    }
    first = await http.post(
        "/v1/messages",
        json={**opts, "messages": [user], "stream": True},
    )
    first.raise_for_status()
    events = [
        json.loads(line[6:])
        for line in first.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1]["type"] == "message_stop"
    (call,) = [
        event["content_block"]
        for event in events
        if event["type"] == "content_block_start"
        and event["content_block"]["type"] == "tool_use"
    ]
    call["input"] = json.loads(
        "".join(
            event["delta"]["partial_json"]
            for event in events
            if event["type"] == "content_block_delta"
            and event["delta"]["type"] == "input_json_delta"
        )
    )
    assert call["name"] == TOOL["name"] and call["input"] == {"path": "tests"}
    result = {"type": "tool_result", "tool_use_id": call["id"], "content": "green"}
    second = await http.post(
        "/v1/messages",
        json={
            **opts,
            "messages": [
                user,
                {"role": "assistant", "content": [call]},
                {"role": "user", "content": [result]},
            ],
        },
    )
    second.raise_for_status()
    assert [b["text"] for b in second.json()["content"] if b["type"] == "text"] == [
        "all green"
    ]


@pytest.mark.parametrize("http_server", ["keep_last", "disabled"], indirect=True)
def test_native_previous_response_chain(http_server):
    app, engine, args = http_server

    async def run():
        await init_app_state(engine, app.state, args, ("generate",))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            client = AsyncOpenAI(
                base_url="http://test/v1", api_key="local", http_client=http
            )
            response = await client.responses.create(
                model="agent", input="plain turn", store=True
            )
            for store in (True, False):
                response = await client.responses.create(
                    model="agent",
                    input="continue",
                    previous_response_id=response.id,
                    store=store,
                )
                assert response.output_text == "all green"

    asyncio.run(run())
    first, second, third = engine.requests
    for parent, child in ((first, second), (second, third)):
        seen = parent.num_computed_tokens
        assert child.prompt_token_ids[:seen] == parent.all_token_ids[:seen]
        assert engine.cache_hits[child.request_id] == 0
    if engine.adapter:
        assert not engine.scheduler.kv_cache_manager.idle
        assert not engine.adapter.active and not engine.adapter.parked


@pytest.mark.parametrize("http_server", ["keep_last", "disabled"], indirect=True)
def test_native_stored_tool_only_continuation_exposes_upstream_history_gap(http_server):
    app, engine, args = http_server

    async def run():
        await init_app_state(engine, app.state, args, ("generate",))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            client = AsyncOpenAI(
                base_url="http://test/v1", api_key="local", http_client=http
            )
            await replay_responses(client, "stored-gap", carry_call=False)

    asyncio.run(run())
    first, second = engine.requests
    tokenizer = engine.renderer.get_tokenizer()
    forwarded = tokenizer.decode(first.all_token_ids[: first.num_computed_tokens])
    continuation = tokenizer.decode(second.prompt_token_ids)
    assert TOOL_TEXT in forwarded
    assert "<tool_call>" not in continuation and "read_status" not in continuation
    assert continuation == "user:check stored-gap\ntool:green\nassistant:<think>"
    assert engine.cache_hits[second.request_id] == 0
    assert (
        second.prompt_token_ids[: first.num_computed_tokens]
        != first.all_token_ids[: first.num_computed_tokens]
    )


def test_native_tool_turns_resume_only_their_own_session(http_server):
    app, engine, args = http_server

    async def run():
        await init_app_state(engine, app.state, args, ("generate",))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            client = AsyncOpenAI(
                base_url="http://test/v1",
                api_key="local",
                http_client=http,
                max_retries=0,
            )
            # Anonymous Chat and Messages still run normally; no idle snapshot.
            await replay_chat(client)
            await replay_messages(http)
            assert not engine.scheduler.kv_cache_manager.idle
            assert all(
                engine.cache_hits[req.request_id] == 0 for req in engine.requests
            )
            await replay_chat(client, "episode")
            assert (
                engine.cache_hits[engine.requests[-1].request_id]
                == engine.requests[-2].num_computed_tokens
            )

            await replay_responses(client, "stored")
            first, second = engine.requests[-2:]
            assert engine.cache_hits[first.request_id] == 0
            assert engine.cache_hits[second.request_id] == first.num_computed_tokens > 0
            idle = engine.scheduler.kv_cache_manager.idle
            snap = idle[None, "stored"]
            assert snap.protected == 1 and snap.retained == 2

            await replay_responses(client, "prefix miss", match=False)
            assert engine.cache_hits[engine.requests[-1].request_id] == 0
            await replay_responses(client, "unstored", store=False)
            assert engine.cache_hits[engine.requests[-1].request_id] > 0
            assert (None, "unstored") in idle
            assert not engine.adapter.active

    asyncio.run(run())


@pytest.mark.parametrize("http_server", ["progressive"], indirect=True)
def test_progressive_http_tool_turns(http_server):
    app, engine, args = http_server

    async def run():
        await init_app_state(engine, app.state, args, ("generate",))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            client = AsyncOpenAI(
                base_url="http://test/v1",
                api_key="local",
                http_client=http,
                max_retries=0,
            )
            await replay_chat(client, "p", "green" + " log" * 28)
            await replay_responses(client, "responses-p")
            await replay_chat(client, observation="green" + " log" * 28)

    asyncio.run(run())
    assert len(engine.requests) == 6
    anonymous = engine.requests[-1]
    assert engine.cache_hits[anonymous.request_id] == 0
    assert engine.peak_evicted[anonymous.request_id] > 0
    assert len(engine.adapter.parked) == 2 and not engine.adapter.active
    for req in engine.requests[1:4:2]:
        spans = req.sampling_params.extra_args["kv_prompt_spans"]
        assert {"fixed", "reasoning", "tool_call", "tool_result"} <= {
            s[1] for s in spans
        }
        assert engine.cache_hits[req.request_id] > 0
    for state in engine.adapter.parked.values():
        events = state.policy.events
        assert events[0]["logical"] == 40
        assert state.policy.first_eviction is not None
        assert state.policy.session_starts[-1]["cause"] == "resume"
    long_request = engine.requests[1]
    chunks = [
        end
        for rid, end, n in engine.forwarded
        if rid == long_request.request_id and end <= long_request.num_prompt_tokens
    ]
    assert len(chunks) >= 3


@pytest.mark.parametrize("http_server", ["progressive"], indirect=True)
def test_react_session_reuses_only_matching_marker_profiles(http_server):
    app, engine, args = http_server
    # The fixture's tool parser uses Qwen markers. Change how the policy labels
    # the template's reasoning region without changing its native tool parser.
    default = ["<tool_call>", "</tool_call>", "<think>", "</think>"]
    custom = ["<tool_call>", "</tool_call>", "<plan>", "</plan>"]

    async def run():
        await init_app_state(engine, app.state, args, ("generate",))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            client = AsyncOpenAI(
                base_url="http://test/v1", api_key="local", http_client=http
            )
            await replay_chat(client, "match", markers=custom)
            await replay_chat(
                client,
                "change",
                markers=default,
                next_markers=custom,
            )

    asyncio.run(run())
    first, second, third, fourth = engine.requests
    assert session_key(first) == session_key(second) == (None, "match", tuple(custom))
    assert session_key(third) != session_key(fourth)
    assert engine.cache_hits[second.request_id] > 0
    assert engine.cache_hits[fourth.request_id] == 0
    layout = second.sampling_params.extra_args["kv_prompt_spans"]
    assert "reasoning" not in {span[1] for span in layout}
    snapshot = engine.scheduler.kv_cache_manager.idle[session_key(second)]
    state = engine.adapter.parked[snapshot.handle]
    assert state.policy.think.start == "<plan>"
    assert state.policy.session_starts[-1]["cause"] == "resume"


@pytest.mark.parametrize("http_server", ["turn_budget"], indirect=True)
def test_turn_end_budget_through_http_and_exact_prefix_resume(http_server):
    app, engine, args = http_server

    async def run():
        await init_app_state(engine, app.state, args, ("generate",))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            client = AsyncOpenAI(
                base_url="http://test/v1", api_key="local", http_client=http
            )
            await replay_chat(client, "turn-budget", "green" + " log" * 28)
            await replay_responses(client, "responses-budget")

    asyncio.run(run())
    for first, second in zip(engine.requests[::2], engine.requests[1::2]):
        snapshot = engine.scheduler.kv_cache_manager.idle[session_key(second)]
        state = engine.adapter.parked[snapshot.handle]
        previous, current = state.policy.events
        assert [previous["reason"], current["reason"]] == ["step", "step"]
        assert engine.peak_evicted[first.request_id] == 0
        assert (
            engine.cache_hits[second.request_id]
            == previous["logical"]
            == first.num_computed_tokens
        )
        assert (
            engine.peak_evicted[second.request_id]
            == previous["before"] - previous["after"]
        )
        for event in (previous, current):
            assert event["peak"] == event["before"] and event["block_size"] == 8
            assert event["after"] == event["fixed"] + event["budget"]
            assert (
                event["freed_pages"] > 0
                and event["full_bytes_after"] < event["full_bytes"]
            )
        assert snapshot.retained == current["after"]
        assert snapshot.limit.next_event == current["logical"] + 384 - snapshot.retained
        assert state.released_pages == previous["freed_pages"] + current["freed_pages"]


@pytest.mark.parametrize("http_server", ["progressive", "turn_budget"], indirect=True)
def test_capacity_during_prefill_terminates_only_that_request(http_server):
    from vllm import SamplingParams
    from vllm.v1.engine import FinishReason

    _, engine, _ = http_server
    sched = engine.scheduler
    params = SamplingParams(
        max_tokens=2,
        extra_args={"kv_prompt_spans": [[400, "fixed", 0]]},
    )
    req = Request("full", [1] * 400, params, None)
    sched.add_request(req)
    while not req.is_finished():
        output = sched.schedule()
        assert output.num_scheduled_tokens[req.request_id] > 0
        end = req.num_computed_tokens
        n = output.num_scheduled_tokens[req.request_id]
        state = engine.adapter.active[req.request_id]
        state.policy.append(end - n, [1] * n, state.protected)
        result = sched.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=["full"],
                sampled_token_ids=[[]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        assert end <= 384
    assert end == 384
    assert result[0].outputs[-1].finish_reason == FinishReason.ERROR
    assert result[0].outputs[-1].stop_reason == "kv_capacity"
    assert not engine.adapter.active and not engine.adapter.parked
