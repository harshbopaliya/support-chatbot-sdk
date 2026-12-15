"""Context-window strategies: decide which stored messages are sent to the model.

The full history is always stored; only what is *sent* is trimmed. Cuts happen only at the start of
a user turn (a user message with text), so a tool_use is never separated from its tool_result,
which providers reject.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

from .providers.base import approx_tokens
from .types import Message, TextBlock, ToolResultBlock, ToolUseBlock


def message_tokens(m: Message) -> int:
    n = 4
    for b in m.content:
        if isinstance(b, TextBlock):
            n += approx_tokens(b.text)
        elif isinstance(b, ToolUseBlock):
            n += approx_tokens(b.name + str(b.input))
        elif isinstance(b, ToolResultBlock):
            n += approx_tokens(b.content)
    return n


def _turn_starts(messages: list[Message]) -> list[int]:
    return [i for i, m in enumerate(messages)
            if m.role == "user" and not any(isinstance(b, ToolResultBlock) for b in m.content)]


class ContextStrategy(Protocol):
    def select(self, messages: list[Message]) -> list[Message]: ...


class TokenWindow:
    """Keep the most recent whole turns that fit in `max_tokens`. The latest turn is always kept."""

    def __init__(self, max_tokens: int = 6000):
        self.max_tokens = max_tokens

    def select(self, messages: list[Message]) -> list[Message]:
        starts = _turn_starts(messages)
        if not starts:
            return messages
        total = sum(message_tokens(m) for m in messages)
        for s in starts:
            if total <= self.max_tokens or s == starts[-1]:
                return messages[s:]
            nxt = next((x for x in starts if x > s), len(messages))
            total -= sum(message_tokens(m) for m in messages[s:nxt])
        return messages[starts[-1]:]


def extractive_summary(dropped: list[Message]) -> str:
    """Cheap default: what the user asked and the bot's first sentence for each dropped turn."""
    parts = []
    for m in dropped:
        if m.text:
            first = re.split(r"(?<=[.!?])\s", m.text.strip(), maxsplit=1)[0][:160]
            parts.append(f"{'User' if m.role == 'user' else 'Assistant'}: {first}")
    if len(parts) > 12:  # keep how it started (often the key facts) and the most recent context
        parts = [*parts[:6], "…", *parts[-6:]]
    return "\n".join(parts)


class SummarizingWindow(TokenWindow):
    """Like TokenWindow, but the dropped prefix is replaced by a summary turn, so long conversations
    keep facts such as the order number from 40 messages ago. Pass an LLM-backed `summarize` in
    production; the default is extractive and free."""

    def __init__(self, max_tokens: int = 6000, summarize: Callable[[list[Message]], str] = extractive_summary):
        super().__init__(max_tokens)
        self.summarize = summarize

    def select(self, messages: list[Message]) -> list[Message]:
        kept = super().select(messages)
        dropped = messages[: len(messages) - len(kept)]
        if not dropped:
            return kept
        summary = Message(role="user", content=[TextBlock(
            "[Summary of the earlier conversation, for context only]\n" + self.summarize(dropped))])
        ack = Message(role="assistant", content=[TextBlock("Understood.")])
        return [summary, ack, *kept]
