"""Provider strategy: any LLM backend that can stream text and tool calls.

A provider yields three kinds of chunks: `TextChunk`, `ToolUseChunk` (a complete tool call) and one
final `Finish`. It raises `ProviderError(retryable=...)`. Everything else (retries, circuit
breaking, fallback) is layered on top in `resilience.py`, so providers stay small.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..types import Message, Usage


@dataclass
class ProviderRequest:
    system: str
    messages: list[Message]
    tools: list[dict[str, Any]] = field(default_factory=list)
    max_tokens: int = 1024


@dataclass
class TextChunk:
    text: str


@dataclass
class ToolUseChunk:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Finish:
    stop_reason: str  # end_turn | tool_use | max_tokens | refusal
    usage: Usage


Chunk = TextChunk | ToolUseChunk | Finish


class Provider(Protocol):
    name: str

    def stream(self, request: ProviderRequest) -> AsyncIterator[Chunk]: ...


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)
