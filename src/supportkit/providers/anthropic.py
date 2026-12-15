"""Claude via the Anthropic API, streaming text and tool calls."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from ..errors import ProviderError
from ..types import Message, TextBlock, ToolResultBlock, ToolUseBlock, Usage
from .base import Chunk, Finish, ProviderRequest, TextChunk, ToolUseChunk


def to_anthropic(messages: list[Message]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        blocks: list[dict[str, Any]] = []
        for b in m.content:
            if isinstance(b, TextBlock):
                if b.text:
                    blocks.append({"type": "text", "text": b.text})
            elif isinstance(b, ToolUseBlock):
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            elif isinstance(b, ToolResultBlock):
                blocks.append({"type": "tool_result", "tool_use_id": b.tool_use_id, "content": b.content,
                               "is_error": b.is_error})
        if blocks:
            out.append({"role": m.role, "content": blocks})
    return out


class AnthropicProvider:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", client: Any = None):
        import anthropic

        self._a = anthropic
        self.client = client or anthropic.AsyncAnthropic(max_retries=0)  # resilience layer owns retries
        self.model, self.effort = model, effort
        self.name = f"anthropic:{model}"

    async def stream(self, request: ProviderRequest) -> AsyncIterator[Chunk]:
        a = self._a
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": request.max_tokens, "system": request.system,
                                  "messages": to_anthropic(request.messages), "output_config": {"effort": self.effort}}
        if request.tools:
            kwargs["tools"] = request.tools
        try:
            async with self.client.messages.stream(**kwargs) as stream:
                async for event in stream:
                    if event.type == "content_block_delta" and event.delta.type == "text_delta":
                        yield TextChunk(event.delta.text)
                msg = await stream.get_final_message()
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APITimeoutError) as exc:
            raise ProviderError(str(exc), retryable=True, status=getattr(exc, "status_code", None)) from exc
        except a.APIStatusError as exc:
            raise ProviderError(str(exc), retryable=exc.status_code == 529, status=exc.status_code) from exc
        for block in msg.content:
            if block.type == "tool_use":
                yield ToolUseChunk(block.id, block.name, json.loads(json.dumps(block.input)))
        yield Finish(msg.stop_reason or "end_turn", Usage(msg.usage.input_tokens, msg.usage.output_tokens))
