# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turn-boundary KV compression for vLLM's GPU Model Runner V2."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_POLICY_PATHS = {
    "fullkv": "vllm.v1.kv_compression.policy.KVCompressionPolicy",
    "actkv": "vllm.v1.kv_compression.methods.actkv.ActKVPolicy",
    "pacekv": "vllm.v1.kv_compression.methods.pacekv.PaceKVPolicy",
}


def compression_config(config: "VllmConfig") -> dict[str, Any] | None:
    additional = config.additional_config
    options = additional.get("kv_compression") if isinstance(additional, dict) else None
    if options is not None and not isinstance(options, dict):
        raise ValueError("kv_compression must be a configuration object")
    policy = options.get("policy") if options else None
    if isinstance(policy, str) and policy in _POLICY_PATHS:
        return dict(options, policy=_POLICY_PATHS[policy])
    return options


def get_prompt_labeler(config: "VllmConfig"):
    options = compression_config(config)
    if options is None:
        return None

    from vllm.utils.import_utils import resolve_obj_by_qualname

    policy = resolve_obj_by_qualname(options["policy"])
    if factory := getattr(policy, "prompt_labeler", None):
        return factory(options.get("options", {}))
    if label := getattr(policy, "label_prompt", None):
        return lambda tokenizer, ids, messages, render, _: label(
            tokenizer, ids, messages, render
        )
    return None


def get_compression_scheduler(
    config: "VllmConfig",
):
    options = compression_config(config)
    if options is None:
        from .monitoring.event_log import resolve_tracing_event_log_path

        if resolve_tracing_event_log_path(config) is None:
            return None
        if (
            config.scheduler_config.scheduler_cls is not None
            or config.model_config.runner_type != "generate"
            or config.model_config.is_diffusion
        ):
            return None

        from .monitoring.tracing_scheduler import (
            TracingAsyncScheduler,
            TracingScheduler,
        )

        return (
            TracingAsyncScheduler
            if config.scheduler_config.async_scheduling
            else TracingScheduler
        )

    from .scheduler import CompressionScheduler

    sched = config.scheduler_config
    if (
        sched.scheduler_cls is not None
        and sched.get_scheduler_cls() is not CompressionScheduler
    ):
        raise ValueError("kv_compression requires CompressionScheduler")
    CompressionScheduler.validate_config(config, options)
    return CompressionScheduler
