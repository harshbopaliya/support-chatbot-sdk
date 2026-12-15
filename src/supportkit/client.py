"""The SDK entry point.

    bot = ChatClient(AnthropicProvider(), system="You are Acme's support assistant.",
                     tools=[lookup_order], store=SQLiteStore("chats.db"))
    conv = bot.conversation(user_id="u_123")
    async for event in conv.stream("Where is order 1042?"):
        ...  # TextDelta / ToolCallStarted / ToolCallFinished / Retrying / Handoff / ErrorEvent / MessageComplete
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .context import ContextStrategy, TokenWindow
from .errors import SupportKitError
from .providers.base import Provider
from .resilience import CircuitBreaker, RetryPolicy, TokenBucket
from .store import ConversationRecord, InMemoryStore, Store
from .tools import Tool, ToolContext, escalate_to_human
from .types import Event

BeforeSend = Callable[[str, ToolContext], str | Awaitable[str]]  # may rewrite text or raise MessageRejected
OnEvent = Callable[[Event, ToolContext], Awaitable[None] | None]  # analytics, logging, tracing

FALLBACK_MESSAGE = ("Sorry, I'm having trouble answering right now. Please try again in a moment, "
                    "or ask for a human and a teammate will help you.")

_PII = [(re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[email]"),
        (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card]"),
        (re.compile(r"\+?\d[\d\s().-]{8,}\d"), "[phone]")]


def redact_pii(text: str, ctx: ToolContext) -> str:
    """Built-in before_send hook: keep emails, card and phone numbers away from the LLM provider."""
    for pattern, label in _PII:
        text = pattern.sub(label, text)
    return text


@dataclass
class ChatClient:
    provider: Provider
    system: str = "You are a helpful customer-support assistant."
    tools: list[Tool] = field(default_factory=list)
    fallbacks: list[Provider] = field(default_factory=list)  # tried in order when the primary is down
    store: Store = field(default_factory=InMemoryStore)
    context: ContextStrategy = field(default_factory=TokenWindow)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    breaker_threshold: int = 5
    breaker_reset_s: float = 30.0
    rate_limit: tuple[int, float] | None = (10, 0.5)  # per user: burst, refill per second
    before_send: list[BeforeSend] = field(default_factory=list)
    on_event: list[OnEvent] = field(default_factory=list)
    max_tool_rounds: int = 4
    max_tokens: int = 1024
    fallback_message: str = FALLBACK_MESSAGE
    enable_handoff: bool = True

    def __post_init__(self) -> None:
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise SupportKitError(f"duplicate tool names: {names}")
        if self.enable_handoff and "escalate_to_human" not in names:
            self.tools = [*self.tools, escalate_to_human]
        self._tools = {t.name: t for t in self.tools}
        self._breakers: dict[str, CircuitBreaker] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._bucket = TokenBucket(*self.rate_limit) if self.rate_limit else None

    def breaker(self, provider: Provider) -> CircuitBreaker:
        if provider.name not in self._breakers:
            self._breakers[provider.name] = CircuitBreaker(provider.name, self.breaker_threshold, self.breaker_reset_s)
        return self._breakers[provider.name]

    def conversation(self, user_id: str, conversation_id: str | None = None,
                     metadata: dict[str, Any] | None = None):
        """Start a conversation, or resume one. Resuming checks ownership: a user can't open someone
        else's conversation by guessing its id."""
        from .conversation import Conversation

        if conversation_id:
            record = self.store.get(conversation_id)
            if record is None or record.user_id != user_id:
                raise LookupError("conversation not found")  # same error either way: no existence leak
        else:
            record = ConversationRecord(user_id=user_id, metadata=dict(metadata or {}))
        return Conversation(self, record)

    def list_conversations(self, user_id: str) -> list[str]:
        return self.store.list_for_user(user_id)
