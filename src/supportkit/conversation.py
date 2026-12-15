"""One conversation: the turn loop, state machine, retries/fallback and persistence.

Turn loop for `stream(user_text)`:

    idempotent replay?  → re-emit the stored answer, no model call
    handed off?         → store the message for the human agent, emit Handoff, no model call
    rate limit, before_send hooks (PII redaction, moderation)
    ┌─ RESPONDING: stream from primary → retries → fallbacks → canned degraded answer
    │  tool calls?  RUNNING_TOOLS: run them concurrently (validated, timed out, errors → model)
    └─ repeat until the model answers without tools (max_tool_rounds)
    save with optimistic concurrency, emit MessageComplete
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .errors import ConversationBusy, InvalidTransition, ProviderError
from .providers.base import Finish, Provider, ProviderRequest, TextChunk, ToolUseChunk
from .store import ConversationRecord
from .tools import ToolContext, run_tool
from .types import (
    TRANSITIONS,
    ErrorEvent,
    Event,
    Handoff,
    Message,
    MessageComplete,
    Retrying,
    Status,
    TextBlock,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

if TYPE_CHECKING:
    from .client import ChatClient


@dataclass
class _Generation:
    text: str = ""
    tool_uses: list[ToolUseBlock] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    provider: str = ""
    degraded: bool = False


class Conversation:
    def __init__(self, client: ChatClient, record: ConversationRecord):
        self.client, self.record = client, record

    # ---- public API ------------------------------------------------------------------------
    @property
    def id(self) -> str:
        return self.record.id

    @property
    def status(self) -> Status:
        return self.record.status

    @property
    def messages(self) -> list[Message]:
        return list(self.record.messages)

    async def send(self, text: str, **kw: Any) -> MessageComplete:
        """Non-streaming convenience: run the turn and return the final event."""
        final = None
        async for ev in self.stream(text, **kw):
            if isinstance(ev, MessageComplete):
                final = ev
        assert final is not None
        return final

    def send_sync(self, text: str, **kw: Any) -> MessageComplete:
        return asyncio.run(self.send(text, **kw))

    async def stream(self, text: str, *, idempotency_key: str | None = None) -> AsyncIterator[Event]:
        lock = self.client._locks.setdefault(self.id, asyncio.Lock())
        if lock.locked():  # double submit from the same user/tab: refuse rather than interleave turns
            raise ConversationBusy(f"{self.id} is already responding")
        async with lock:
            self._reload()
            if idempotency_key and idempotency_key in self.record.idempotency:
                async for ev in self._replay(idempotency_key):
                    yield ev
                return
            async for ev in self._turn(text, idempotency_key):
                await self._notify(ev)
                yield ev

    async def hand_back_to_bot(self) -> None:
        self._reload()
        self._transition(Status.ACTIVE)
        self.client.store.save(self.record)

    async def close(self) -> None:
        self._reload()
        self._transition(Status.CLOSED)
        self.client.store.save(self.record)

    def add_agent_message(self, text: str, agent: str) -> None:
        """A human agent replies while the conversation is handed off."""
        self._reload()
        self.record.messages.append(Message("assistant", [TextBlock(text)], meta={"human_agent": agent}))
        self.client.store.save(self.record)

    # ---- internals ---------------------------------------------------------------------------
    @property
    def _ctx(self) -> ToolContext:
        return ToolContext(self.record.user_id, self.record.id, dict(self.record.metadata))

    def _reload(self) -> None:
        if self.record.version and (fresh := self.client.store.get(self.id)):
            self.record = fresh

    def _transition(self, to: Status) -> None:
        if to != self.record.status and to not in TRANSITIONS[self.record.status]:
            raise InvalidTransition(f"{self.record.status.value} → {to.value}")
        self.record.status = to

    async def _notify(self, ev: Event) -> None:
        for hook in self.client.on_event:
            with contextlib.suppress(Exception):  # an analytics bug must not break the chat
                res = hook(ev, self._ctx)
                if inspect.isawaitable(res):
                    await res

    async def _replay(self, key: str) -> AsyncIterator[Event]:
        saved = self.record.idempotency[key]
        yield TextDelta(saved["text"])
        yield MessageComplete(saved["message_id"], saved["text"], {"input_tokens": 0, "output_tokens": 0},
                              saved.get("provider", ""), saved.get("degraded", False), replayed=True)

    async def _turn(self, text: str, idempotency_key: str | None) -> AsyncIterator[Event]:
        c, rec = self.client, self.record
        if rec.status == Status.CLOSED:
            raise InvalidTransition("conversation is closed")
        if c._bucket:
            c._bucket.take(rec.user_id)
        for hook in c.before_send:
            res = hook(text, self._ctx)
            text = await res if inspect.isawaitable(res) else res
        rec.messages.append(Message("user", [TextBlock(text)]))

        if rec.status == Status.HANDED_OFF:
            c.store.save(rec)
            yield Handoff("a human agent is handling this conversation")
            yield MessageComplete(rec.messages[-1].id, "", {"input_tokens": 0, "output_tokens": 0}, "human_agent")
            return

        self._transition(Status.RESPONDING)
        turn_text, usage, last_msg, provider_name, degraded, handoff = [], Usage(), None, "", False, None
        for round_no in range(c.max_tool_rounds + 1):
            allow_tools = round_no < c.max_tool_rounds  # last round: force a plain answer
            gen = _Generation()
            async for ev in self._generate(gen, allow_tools):
                yield ev
            usage += gen.usage
            provider_name, degraded = gen.provider, degraded or gen.degraded
            last_msg = Message("assistant", [TextBlock(gen.text), *gen.tool_uses],
                               meta={"provider": gen.provider, "degraded": gen.degraded})
            rec.messages.append(last_msg)
            turn_text.append(gen.text)
            if not gen.tool_uses:
                break
            self._transition(Status.RUNNING_TOOLS)
            results = []
            for tu in gen.tool_uses:
                yield ToolCallStarted(tu.id, tu.name, tu.input)
            outcomes = await asyncio.gather(*(self._run_tool(tu) for tu in gen.tool_uses))
            for tu, out in zip(gen.tool_uses, outcomes, strict=True):
                yield ToolCallFinished(tu.id, tu.name, out.ok, out.output, out.duration_ms)
                results.append(ToolResultBlock(tu.id, out.output, is_error=not out.ok))
                tool = c._tools.get(tu.name)
                if tool and tool.handoff and out.ok:
                    handoff = tu.input.get("reason", "handoff requested")
            rec.messages.append(Message("user", list(results)))
            self._transition(Status.RESPONDING)

        rec.usage += usage
        final_text = "".join(turn_text).strip()
        if idempotency_key:
            rec.idempotency[idempotency_key] = {"text": final_text, "message_id": last_msg.id,
                                                "provider": provider_name, "degraded": degraded}
        if handoff:
            self._transition(Status.HANDED_OFF)
        else:
            self._transition(Status.ACTIVE)
        c.store.save(rec)  # raises ConflictError if another writer got there first
        if handoff:
            yield Handoff(handoff)
        yield MessageComplete(last_msg.id, final_text, vars(usage).copy(), provider_name, degraded)

    async def _run_tool(self, tu: ToolUseBlock):
        from .tools import ToolOutcome

        tool = self.client._tools.get(tu.name)
        if tool is None:
            return ToolOutcome(False, f"unknown tool {tu.name!r}", 0.0)
        return await run_tool(tool, tu.input, self._ctx)

    async def _generate(self, gen: _Generation, allow_tools: bool) -> AsyncIterator[Event]:
        """Stream one assistant message, surviving provider failures.

        Per provider: up to `max_attempts` with exponential backoff, guarded by its circuit breaker.
        Failures that happen after text was streamed emit `Retrying(discard_partial=True)` so the UI
        clears the half-written answer. If every provider fails, the user gets the canned fallback
        message (marked degraded) instead of an exception.
        """
        c = self.client
        req = ProviderRequest(system=c.system, messages=c.context.select(self.record.messages),
                              tools=[t.spec() for t in c.tools] if allow_tools else [], max_tokens=c.max_tokens)
        chain: list[Provider] = [c.provider, *c.fallbacks]
        attempt_no = 0
        for p_index, provider in enumerate(chain):
            breaker = c.breaker(provider)
            for attempt in range(1, c.retry.max_attempts + 1):
                try:
                    breaker.before_call()
                except ProviderError as exc:  # circuit open: skip straight to the next provider
                    yield ErrorEvent("circuit_open", str(exc), recoverable=True)
                    break
                attempt_no += 1
                text: list[str] = []
                tool_uses: list[ToolUseBlock] = []
                try:
                    async for chunk in self._guarded(provider, req):
                        if isinstance(chunk, TextChunk):
                            text.append(chunk.text)
                            yield TextDelta(chunk.text)
                        elif isinstance(chunk, ToolUseChunk):
                            tool_uses.append(ToolUseBlock(chunk.id, chunk.name, chunk.input))
                        elif isinstance(chunk, Finish):
                            gen.usage = chunk.usage
                    breaker.record_success()
                    gen.text, gen.tool_uses, gen.provider = "".join(text), tool_uses, provider.name
                    return
                except (ProviderError, TimeoutError) as exc:
                    breaker.record_failure()
                    retryable = isinstance(exc, TimeoutError) or exc.retryable
                    reason = f"{provider.name}: {exc or 'timed out'}"
                    last_try = not retryable or attempt == c.retry.max_attempts
                    has_next = p_index + 1 < len(chain)
                    if last_try and not has_next:
                        if text:
                            yield Retrying(attempt_no, reason, discard_partial=True)
                        break
                    yield Retrying(attempt_no, reason if not last_try else f"{reason}; switching to {chain[p_index + 1].name}",
                                   discard_partial=bool(text))
                    if last_try:
                        break
                    await asyncio.sleep(c.retry.delay(attempt))
        gen.text, gen.provider, gen.degraded = c.fallback_message, "fallback", True
        yield ErrorEvent("provider_unavailable", "all providers failed; sent the fallback message", recoverable=True)
        yield TextDelta(c.fallback_message)

    async def _guarded(self, provider: Provider, req: ProviderRequest) -> AsyncIterator[Any]:
        """First-token, idle and total timeouts around a provider stream."""
        r = self.client.retry
        agen = provider.stream(req).__aiter__()
        try:
            async with asyncio.timeout(r.total_timeout_s):
                first = True
                while True:
                    try:
                        chunk = await asyncio.wait_for(anext(agen), r.first_token_timeout_s if first else r.idle_timeout_s)
                    except StopAsyncIteration:
                        return
                    first = False
                    yield chunk
        finally:
            with contextlib.suppress(Exception):
                await agen.aclose()
