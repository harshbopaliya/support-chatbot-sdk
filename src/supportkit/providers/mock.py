"""Scripted provider for tests, demos and local development without an API key."""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from ..errors import ProviderError
from ..types import ToolResultBlock, Usage
from .base import Chunk, Finish, ProviderRequest, TextChunk, ToolUseChunk, approx_tokens


@dataclass
class MockTurn:
    text: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    fail: ProviderError | None = None  # raise before any output
    fail_after_chars: int | None = None  # raise mid-stream, after this much text was streamed
    delay_s: float = 0.0  # before the first token


Responder = Callable[[ProviderRequest], MockTurn]


class MockProvider:
    """Plays `script` turn by turn (or calls `responder` for each request).
    Every request is recorded in `.requests` so tests can assert what the model was sent."""

    def __init__(self, script: list[MockTurn] | None = None, responder: Responder | None = None,
                 name: str = "mock", chunk_chars: int = 6, token_delay_s: float = 0.0):
        self.script, self.responder = list(script or []), responder
        self.name, self.chunk_chars, self.token_delay_s = name, chunk_chars, token_delay_s
        self.requests: list[ProviderRequest] = []

    def _next(self, req: ProviderRequest) -> MockTurn:
        if self.responder:
            return self.responder(req)
        if not self.script:
            return MockTurn(text="(mock) I don't have a scripted reply for that.")
        return self.script.pop(0)

    async def stream(self, request: ProviderRequest) -> AsyncIterator[Chunk]:
        self.requests.append(request)
        turn = self._next(request)
        if turn.delay_s:
            await asyncio.sleep(turn.delay_s)
        if turn.fail:
            raise turn.fail
        sent = 0
        for i in range(0, len(turn.text), self.chunk_chars):
            piece = turn.text[i:i + self.chunk_chars]
            if turn.fail_after_chars is not None and sent >= turn.fail_after_chars:
                raise ProviderError("mock: connection reset mid-stream", retryable=True)
            yield TextChunk(piece)
            sent += len(piece)
            if self.token_delay_s:
                await asyncio.sleep(self.token_delay_s)
        for name, args in turn.tool_calls:
            yield ToolUseChunk(f"tu_{uuid.uuid4().hex[:8]}", name, args)
        prompt = request.system + "".join(m.text for m in request.messages)
        yield Finish("tool_use" if turn.tool_calls else "end_turn", Usage(approx_tokens(prompt), approx_tokens(turn.text)))


def support_demo_responder(req: ProviderRequest) -> MockTurn:
    """A tiny rule-based "model" for the example app: calls tools for orders and handoff."""
    last = req.messages[-1]
    results = [b for b in last.content if isinstance(b, ToolResultBlock)]
    if results:
        r = results[0]
        if r.is_error:
            return MockTurn(text=f"Sorry, I couldn't look that up ({r.content}). Could you double-check the order number?")
        if "human agent" in r.content:
            return MockTurn(text="I've passed you to a teammate. They'll pick this up shortly.")
        return MockTurn(text=f"Here's what I found: {r.content}")
    text = last.text.lower()
    if m := re.search(r"\b(?:order\s*#?\s*)?(\d{3,})\b", text):
        return MockTurn(text="Let me check that order. ", tool_calls=[("lookup_order", {"order_id": m.group(1)})])
    if re.search(r"\b(human|agent|person|representative)\b", text):
        return MockTurn(tool_calls=[("escalate_to_human", {"reason": "user asked for a human"})])
    if "refund" in text:
        return MockTurn(text="Refunds are issued within 5 business days of us receiving the return.")
    return MockTurn(text="I can help with orders, returns and shipping. What do you need?")
