# SPDX-License-Identifier: Apache-2.0
"""Optional text boundaries supplied by a model client."""

from collections.abc import Mapping
from typing import Any

MARKERS_ARG = "kv_markers"
MarkerProfile = tuple[str, str, str, str]
QWEN_MARKERS: MarkerProfile = ("<tool_call>", "</tool_call>", "<think>", "</think>")


def request_markers(extra_args: Mapping[str, Any] | None) -> MarkerProfile | None:
    if not extra_args or MARKERS_ARG not in extra_args:
        return None
    markers = extra_args[MARKERS_ARG]
    if (
        not isinstance(markers, (list, tuple))
        or len(markers) != 4
        or any(not isinstance(marker, str) or not marker.strip() for marker in markers)
    ):
        raise ValueError(
            "kv_markers requires [action_start, action_end, think_start, think_end]"
        )
    action_start, action_end, think_start, think_end = markers
    return action_start, action_end, think_start, think_end
