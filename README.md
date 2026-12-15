# supportkit: an embeddable LLM support-chat SDK

supportkit is a Python SDK for adding a support assistant to an application. The host app brings:

- a model provider
- its tools
- a place to store conversations

The SDK handles the conversation loop: streaming, tool calls, state, retries, fallback, human
handoff and persistence. What the host app gets back is a typed event stream.

## Overview

Building a support chat means more than calling a model. The reply has to stream, tool calls need
to run safely against the user's own data, a provider outage must not break the chat, and a
conversation has to survive restarts and double submits. supportkit packages these concerns behind
one `ChatClient` and one `Conversation` object, so the host app only renders events.

## Features

- Streaming replies as typed events (`text`, `tool_call`, `tool_result`, `retrying`, `handoff`,
  `error`, `done`), each with `to_dict()` for SSE or WebSocket forwarding.
- Tool calling: a `@tool` decorator builds the JSON schema from type hints. Arguments are validated,
  tools run concurrently within a turn, and a per-call timeout applies.
- Injected `ToolContext` that the model cannot see or set, so tools can scope data to the
  authenticated user.
- Persisted conversations in `SQLiteStore` (optimistic concurrency) or `InMemoryStore`.
- Idempotency keys, so a retried request returns the stored answer without another model call.
- Timeouts, retries with backoff and jitter, a circuit breaker per provider, fallback providers and
  a canned degraded answer when every provider is down.
- Human handoff through a built-in `escalate_to_human` tool, with `add_agent_message()` and
  `hand_back_to_bot()`.
- Before-send hooks, including a built-in `redact_pii` hook that masks emails, card numbers and
  phone numbers.
- Per-user rate limiting and context windows (`TokenWindow`, `SummarizingWindow`).
- An Anthropic provider (optional extra) and a scripted `MockProvider` for offline use and tests.

## Quick start

```python
from supportkit import ChatClient, SQLiteStore, ToolContext, redact_pii, tool
from supportkit.providers.anthropic import AnthropicProvider

@tool(description="Look up one of the current user's orders.", timeout_s=5)
def lookup_order(order_id: str, ctx: ToolContext) -> dict:
    return orders.get(order_id, owner=ctx.user_id)          # ctx is injected, invisible to the model

bot = ChatClient(AnthropicProvider("claude-opus-5-5"), system="You are Acme's support assistant.",
                 tools=[lookup_order], fallbacks=[AnthropicProvider("claude-haiku-5-5")],
                 store=SQLiteStore("chats.db"), before_send=[redact_pii])

conv = bot.conversation(user_id=current_user.id)            # or bot.conversation(uid, conversation_id)
async for ev in conv.stream("Where is order 1042?", idempotency_key=request_id):
    match ev.type:
        case "text":        ui.append(ev.text)
        case "retrying":    ui.clear_partial() if ev.discard_partial else ui.show_reconnecting()
        case "tool_call":   ui.show_spinner(ev.name)
        case "handoff":     ui.show_human_joined(ev.reason)
        case "done":        ui.finish(ev.message_id, degraded=ev.degraded)
```

`orders` and `current_user` in the snippet stand for the host app's own objects.

## Architecture

```mermaid
classDiagram
    class ChatClient {
      provider: Provider
      fallbacks: list~Provider~
      tools: list~Tool~
      store: Store
      context: ContextStrategy
      retry: RetryPolicy
      before_send / on_event hooks
      conversation(user_id, id?) Conversation
    }
    class Conversation {
      status: Status
      stream(text, idempotency_key) AsyncIterator~Event~
      send(text) MessageComplete
      hand_back_to_bot() / close() / add_agent_message()
    }
    class Provider { <<strategy>> stream(request) chunks }
    class Store { <<strategy>> get() save(record) list_for_user() }
    class ContextStrategy { <<strategy>> select(messages) }
    ChatClient --> Conversation
    ChatClient o-- Provider
    ChatClient o-- Store
    ChatClient o-- ContextStrategy
    ChatClient --> CircuitBreaker : one per provider
    Provider <|.. AnthropicProvider
    Provider <|.. MockProvider
    Store <|.. InMemoryStore
    Store <|.. SQLiteStore
    ContextStrategy <|.. TokenWindow
    TokenWindow <|-- SummarizingWindow
```

```mermaid
stateDiagram-v2
    [*] --> ACTIVE
    ACTIVE --> RESPONDING: user message
    RESPONDING --> RUNNING_TOOLS: tool calls
    RUNNING_TOOLS --> RESPONDING: results back to the model
    RESPONDING --> ACTIVE: answer complete (or degraded fallback)
    RESPONDING --> HANDED_OFF: escalate_to_human
    RUNNING_TOOLS --> HANDED_OFF
    HANDED_OFF --> ACTIVE: hand_back_to_bot()
    ACTIVE --> CLOSED
    HANDED_OFF --> CLOSED
```

## Design decisions

### Event stream

The SDK emits typed events instead of a bare token iterator. A chat UI needs more than text:
it has to show tool progress, clear half-written text when the provider retries mid-stream, show a
handoff, and mark degraded answers. Every event has a `type` and `to_dict()`, so forwarding it
over SSE or WebSocket is one line.

| Event | When it is emitted |
|---|---|
| `text` | a chunk of assistant text |
| `tool_call`, `tool_result` | around each tool execution, with `ok` and the duration |
| `retrying` | the provider failed. `discard_partial` says whether the text already shown must be cleared. |
| `handoff` | a human now owns the conversation |
| `error` | something recoverable happened, such as an open circuit or every provider being down |
| `done` | the final message id, full text, token usage, which provider answered, `degraded`, `replayed` |

### Tool calling

- `@tool` builds the JSON schema from the type hints. `Literal` values become enums, and
  `Optional` and `list` are supported.
- Arguments are validated before the call. Bad arguments, unknown tools, exceptions and timeouts
  go back to the model as `is_error` tool results it can recover from. They are never raised into
  the host app.
- Tools from the same turn run concurrently.
- `ctx: ToolContext` (user id, conversation id, host metadata) is injected and left out of the
  schema. The model can't choose *whose* order it looks up. The example app's tool scopes every
  lookup to the authenticated user.
- `max_tool_rounds` stops tool-call loops. The last round is sent without tools, so the model has
  to answer in text.

### State and persistence

- Conversations are records in a `Store`. `SQLiteStore` uses optimistic concurrency: the version
  check is in the `UPDATE ... WHERE version = ?`, so two workers or two tabs can't silently
  overwrite each other's turns. The loser gets a `ConflictError`.
- In-process, a per-conversation lock turns a double submit into `ConversationBusy` instead of two
  interleaved turns.
- **Idempotency keys.** A client that retries a request after a network blip gets the stored
  answer replayed (`replayed: true`). The model isn't called again, and the user message isn't
  duplicated.
- Resuming checks ownership. Another user's conversation id raises the same `LookupError` as a
  missing one, so the error doesn't reveal whether the id exists.
- **Context.** The full history is always stored; only what is *sent* is trimmed.
  - `TokenWindow` keeps the most recent whole turns that fit. It cuts only at user-turn
    boundaries, so a `tool_use` is never separated from its `tool_result`.
  - `SummarizingWindow` replaces the dropped prefix with a summary. Its default extractive
    summariser keeps both how the conversation started and its latest turns. You can plug in an
    LLM summariser.

### Failure handling

Each step runs in this order:

1. **Timeouts:** for the first token, between chunks, and for the whole generation, so a stalled
   stream counts as a failure.
2. **Retries:** for retryable errors (429, 5xx, 529, network, timeout), with exponential backoff
   and jitter. A non-retryable error (400) moves straight to the next provider.
3. **Circuit breaker per provider:** after N consecutive failures, the SDK stops calling that
   provider for a cooldown. Then it lets one half-open trial request through. A dead primary
   costs milliseconds, not three timeouts per message.
4. **Fallback providers:** tried in order. The `done` event says which provider answered.
5. **Graceful degradation:** if everything is down, the user gets a canned message, marked
   `degraded`. The conversation stays `ACTIVE` and consistent, and the host app never sees an
   exception mid-chat.

A mid-stream failure emits `retrying(discard_partial=true)`, and only the successful attempt's text
is persisted.

### Hooks

- `before_send` hooks can rewrite or reject a user message before it is stored or sent.
  `redact_pii` is built in and masks emails, card numbers and phone numbers. A moderation hook
  raising `MessageRejected` leaves no trace.
- `on_event` hooks are for analytics and tracing. An exception inside one is swallowed, so an
  analytics bug can't break the chat.
- A per-user token bucket limits message rate.

### Human handoff

`escalate_to_human` is built in. Once it is called, the conversation is `HANDED_OFF`: new user
messages are stored for the human agent, the model is not called, `add_agent_message()` records
the agent's replies, and `hand_back_to_bot()` returns control to the bot.

## Project structure

```
src/supportkit/
  client.py          ChatClient, redact_pii
  conversation.py    Conversation: stream/send, turn loop, idempotency, handoff
  context.py         TokenWindow, SummarizingWindow
  resilience.py      RetryPolicy, CircuitBreaker, TokenBucket
  store.py           Store protocol, InMemoryStore, SQLiteStore
  tools.py           @tool, ToolContext, argument validation, escalate_to_human
  types.py           messages, statuses, typed events
  errors.py          SupportKitError and its subclasses
  providers/         base Provider protocol, AnthropicProvider, MockProvider
examples/
  app.py             FastAPI host that streams events over SSE
  widget.html        small chat UI for the example app
tests/               test_sdk.py, test_example_app.py
```

## Getting started

Requirements: Python 3.11 or newer. The core SDK has no runtime dependencies.

```bash
pip install -e .                  # core SDK
pip install -e ".[anthropic]"     # adds the Anthropic provider
pip install -e ".[example]"       # adds FastAPI and Uvicorn for the example app
```

Run the example app:

```bash
pip install -e ".[example]"
uvicorn examples.app:app --port 8020        # http://localhost:8020 (mock model without ANTHROPIC_API_KEY)
```

With `ANTHROPIC_API_KEY` set, the example uses the Anthropic provider. Without it, the example uses
a rule-based mock model. The conversation database defaults to `examples/chats.db` and can be
changed with `CHAT_DB`.

## Example app

`examples/app.py` is a FastAPI host that streams events over SSE. `examples/widget.html` is a small
chat UI for it.

I tested it in the browser. The answer to "where is order 1042?" streams in after the
`lookup_order` call. "I want a human" triggers the handoff, and the UI shows that a teammate
has joined.

## Testing

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests examples
```

`pytest` runs 24 tests, all offline with the scripted `MockProvider`:

- **Tool calls:** a tool round trip with context injection; bad arguments, unknown tools and
  exceptions returned to the model; parallel tools; tool timeouts; the forced plain answer after
  the round limit.
- **Failures and retries:** a retry before the first token; a mid-stream failure that discards
  partial text; a first-token timeout; a non-retryable error going to the fallback; graceful
  degradation; the circuit breaker skipping a dead provider; half-open recovery.
- **State and concurrency:** idempotent replay; double-submit refusal; SQLite resume after a
  restart; the ownership check; a version conflict; handoff and hand-back; a closed conversation.
- **Hooks:** PII never reaches the provider; a rejecting hook stores nothing; per-user rate limits;
  a broken analytics hook.
- **Context:** context windows never orphan tool results, and the summary keeps early facts.
- **Formats and the example app:** Anthropic message conversion, and the example app over SSE,
  including cross-user isolation.

CI runs `ruff check` and `pytest -q` on Python 3.12.

## Limitations

The Anthropic provider wasn't run against the live API here, because no API key was available.
