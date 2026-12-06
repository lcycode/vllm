# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Carry compression metadata from rendered inputs to an engine request."""

import asyncio

from . import compression_config
from .markers import request_markers
from .schedule import validate_layout


def prepare_compression_input(config, params, inputs):
    if compression_config(config) is None:
        return
    extra = dict(params.extra_args or {})
    if inputs["type"] == "token" and "kv_prompt_spans" in inputs:
        extra["kv_prompt_spans"] = inputs["kv_prompt_spans"]
    if "kv_prompt_spans" in extra:
        validate_layout(
            extra["kv_prompt_spans"], len(inputs.get("prompt_token_ids") or [])
        )
    request_markers(extra)
    if "kv_protected_tokens" in extra:
        count = extra["kv_protected_tokens"]
        if type(count) is not int or count < 0:
            raise ValueError("kv_protected_tokens must be a nonnegative integer")
    params.extra_args = extra or None


async def label_rendered_prompt(
    label, renderer, engine_input, conversation, chat_params, request
):
    from vllm.renderers.hf import (
        _consolidate_system_messages,
        _convert_developer_to_system,
        _detect_developer_role_support,
        resolve_chat_template,
        safe_apply_chat_template,
    )

    tokenizer = renderer.get_tokenizer()
    kwargs = chat_params.get_apply_chat_template_kwargs()
    template = resolve_chat_template(
        tokenizer,
        chat_template=kwargs.get("chat_template"),
        tools=kwargs.get("tools"),
        model_config=renderer.config.model_config,
    )
    if (
        template is not None
        and any(m["role"] == "developer" for m in conversation)
        and not _detect_developer_role_support(template)
    ):
        # The native renderer hoists these messages into the leading system
        # message. Label that same order before rendering individual prefixes.
        conversation = _consolidate_system_messages(
            _convert_developer_to_system(conversation)
        )

    def render(history, generation):
        options = dict(kwargs, tokenize=False)
        if not generation:
            options.update(add_generation_prompt=False, continue_final_message=False)
        return safe_apply_chat_template(
            renderer.config.model_config, tokenizer, history, **options
        )

    engine_input["kv_prompt_spans"] = await asyncio.to_thread(
        label,
        tokenizer,
        engine_input["prompt_token_ids"],
        conversation,
        render,
        getattr(request, "vllm_xargs", None),
    )
    # The split render/generate route rebuilds EngineInput from its wire model;
    # keep the same verified spans in its ordinary sampling metadata as well.
    request.vllm_xargs = {
        **(getattr(request, "vllm_xargs", None) or {}),
        "kv_prompt_spans": engine_input["kv_prompt_spans"],
    }
    # Responses clients such as Codex already send a stable native cache key.
    # Only compression consumes it; no client-side policy metadata is needed.
    if identity := getattr(request, "prompt_cache_key", None):
        request.vllm_xargs.setdefault("kv_session", identity)
