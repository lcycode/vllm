# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Detect action regions in generated text by matching the model's tool-call template.

The paper matches generated tokens against the model's output template, such as Qwen
function calling or OpenAI Harmony. Matching decoded text also supports markers split
across multiple tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

TEMPLATES = {
    "qwen": ("<tool_call>", "</tool_call>"),
    "harmony": ("<|channel|>commentary to=", "<|call|>"),
}


@dataclass
class ActionRegionDetector:
    start: str = "<tool_call>"
    end: str = "</tool_call>"

    def __post_init__(self):
        self.reset()

    @classmethod
    def for_template(cls, name: str) -> ActionRegionDetector:
        s, e = TEMPLATES[name]
        return cls(s, e)

    def reset(self) -> None:
        self.buf = ""
        self.inside = False
        self.closed = False  # an action region finished during this round

    def feed(self, piece: str) -> tuple[bool, bool]:
        """Feed the decoded text of one generated token.

        Returns (is_action_token, entered). An action includes every token from the
        one completing its start marker through the one completing its end marker.
        `entered` marks the opening token so policies can reset their region state.
        """
        self.buf += piece
        entered = False
        if not self.inside:
            idx = self.buf.find(self.start)
            if idx < 0:
                self.buf = (
                    self.buf[-(len(self.start) - 1) :] if len(self.start) > 1 else ""
                )
                return False, False
            self.inside, entered = True, True
            self.buf = self.buf[idx + len(self.start) :]
        end_at = self.buf.find(self.end)
        if end_at >= 0:
            self.inside = False
            self.closed = True
            # One decoded piece may also start the next opening marker.
            self.buf = self.buf[end_at + len(self.end) :]
        return True, entered
