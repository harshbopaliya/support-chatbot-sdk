import asyncio
import json
import time

import pytest

from supportkit import (
    ChatClient,
    ConflictError,
    ConversationBusy,
    InvalidTransition,
    MessageRejected,
    MockProvider,
    MockTurn,
    ProviderError,
    RateLimited,
    RetryPolicy,
    SQLiteStore,
    Status,
    SummarizingWindow,
    TokenWindow,
    ToolContext,
    redact_pii,
    tool,
)
from supportkit.providers.anthropic import to_anthropic
from supportkit.resilience import BreakerState, CircuitBreaker
from supportkit.types import Message, TextBlock, ToolResultBlock, ToolUseBlock

FAST = RetryPolicy(base_delay_s=0.001, max_delay_s=0.002, first_token_timeout_s=0.2, idle_timeout_s=0.2, total_timeout_s=2)


@tool(description="Look up an order")
def lookup_order(order_id: str, ctx: ToolContext) -> dict:
    return {"order_id": order_id, "status": "shipped", "user": ctx.user_id}


def bot(provider, **kw) -> ChatClient:
    kw.setdefault("retry", FAST)
    kw.setdefault("rate_limit", None)
    return ChatClient(provider, tools=kw.pop("tools", [lookup_order]), **kw)


async def collect(conv, text, **kw):
    return [ev async for ev in conv.stream(text, **kw)]


def types(events):
    return [e.type for e in events]


# ---- streaming & tools ------------------------------------------------------------------------------
async def test_tool_round_trip_and_context_injection():
    p = MockProvider([MockTurn("Checking. ", tool_calls=[("lookup_order", {"order_id": "7"})]), MockTurn("It shipped.")])
    conv = bot(p).conversation("alice")
    evs = await collect(conv, "where is 7?")
    kinds = types(evs)
    assert kinds.index("tool_call") < kinds.index("tool_result") < len(kinds) - 2 and kinds[-1] == "done"
    result = next(e for e in evs if e.type == "tool_result")
    assert result.ok and json.loads(result.output)["user"] == "alice"  # injected by the SDK, not the model
    spec = next(t for t in p.requests[0].tools if t["name"] == "lookup_order")
    assert "ctx" not in spec["input_schema"]["properties"]  # the model can't pick whose order
    assert evs[-1].text == "Checking. It shipped."
    # the second request carries the tool result back to the model
    assert isinstance(p.requests[1].messages[-1].content[0], ToolResultBlock)
    assert conv.status == Status.ACTIVE


async def test_bad_tool_args_unknown_tools_and_exceptions_go_back_to_model():
    @tool()
    def boom(x: int) -> str:
        raise RuntimeError("database is down")

    p = MockProvider([MockTurn(tool_calls=[("lookup_order", {"order_id": 7}), ("nope", {}), ("boom", {"x": 1})]),
                      MockTurn("Sorry about that.")])
    evs = await collect(bot(p, tools=[lookup_order, boom]).conversation("u"), "hi")
    results = {e.name: e for e in evs if e.type == "tool_result"}
    assert not results["lookup_order"].ok and "must be string" in results["lookup_order"].output
    assert "unknown tool" in results["nope"].output
    assert "database is down" in results["boom"].output
    assert all(b.is_error for b in p.requests[1].messages[-1].content)


async def test_parallel_tools_and_tool_timeout():
    @tool(timeout_s=0.05)
    async def slow() -> str:
        await asyncio.sleep(1)
        return "never"

    @tool()
    async def nap(n: int) -> str:
        await asyncio.sleep(0.15)
        return str(n)

    p = MockProvider([MockTurn(tool_calls=[("nap", {"n": 1}), ("nap", {"n": 2}), ("slow", {})]), MockTurn("ok")])
    t0 = time.perf_counter()
    evs = await collect(bot(p, tools=[nap, slow]).conversation("u"), "go")
    assert time.perf_counter() - t0 < 0.3  # the two 150 ms tools ran concurrently
    slow_res = next(e for e in evs if e.type == "tool_result" and e.name == "slow")
    assert not slow_res.ok and "timed out" in slow_res.output


async def test_tool_round_limit_forces_a_plain_answer():
    looping = MockProvider(responder=lambda req: MockTurn("again", tool_calls=[("lookup_order", {"order_id": "1"})])
                           if req.tools else MockTurn("Here is what I have."))
    evs = await collect(bot(looping, max_tool_rounds=2).conversation("u"), "x")
    assert len(looping.requests) == 3 and looping.requests[-1].tools == []
    assert evs[-1].text.endswith("Here is what I have.")


# ---- failure handling ----------------------------------------------------------------------------
async def test_retry_before_first_token():
    p = MockProvider([MockTurn(fail=ProviderError("529 overloaded", retryable=True)), MockTurn("hello")])
    evs = await collect(bot(p).conversation("u"), "hi")
    retry = next(e for e in evs if e.type == "retrying")
    assert not retry.discard_partial and evs[-1].text == "hello"


async def test_mid_stream_failure_discards_partial_text():
    p = MockProvider([MockTurn("The answer is forty", fail_after_chars=6), MockTurn("The answer is 42.")])
    conv = bot(p).conversation("u")
    evs = await collect(conv, "q")
    i = types(evs).index("retrying")
    assert evs[i].discard_partial and "".join(e.text for e in evs[:i] if e.type == "text") == "The an"
    assert evs[-1].text == "The answer is 42."
    assert conv.messages[-1].text == "The answer is 42."  # nothing half-written persisted


async def test_first_token_timeout_retries():
    p = MockProvider([MockTurn("late", delay_s=1.0), MockTurn("on time")])
    evs = await collect(bot(p).conversation("u"), "q")
    assert "retrying" in types(evs) and evs[-1].text == "on time"


async def test_non_retryable_goes_to_fallback_provider():
    primary = MockProvider([MockTurn(fail=ProviderError("400 bad request", retryable=False))], name="primary")
    backup = MockProvider([MockTurn("from backup")], name="backup")
    evs = await collect(bot(primary, fallbacks=[backup]).conversation("u"), "q")
    assert len(primary.requests) == 1  # not retried
    assert "switching to backup" in next(e for e in evs if e.type == "retrying").reason
    assert evs[-1].provider == "backup" and evs[-1].text == "from backup"


async def test_everything_down_degrades_gracefully():
    down = MockProvider(responder=lambda r: MockTurn(fail=ProviderError("503", retryable=True)))
    client = bot(down, fallback_message="We're having trouble, a human can help.")
    conv = client.conversation("u")
    evs = await collect(conv, "q")
    assert len(down.requests) == FAST.max_attempts
    assert "error" in types(evs) and evs[-1].degraded and evs[-1].text == "We're having trouble, a human can help."
    assert conv.status == Status.ACTIVE  # the conversation is still usable


async def test_circuit_breaker_skips_a_dead_provider():
    down = MockProvider(responder=lambda r: MockTurn(fail=ProviderError("503", retryable=True)), name="dead")
    backup = MockProvider(responder=lambda r: MockTurn("backup ok"), name="backup")
    client = bot(down, fallbacks=[backup], breaker_threshold=3, retry=RetryPolicy(max_attempts=3, base_delay_s=0.001))
    conv = client.conversation("u")
    await collect(conv, "1")
    assert client.breaker(down).state == BreakerState.OPEN and len(down.requests) == 3
    evs = await collect(conv, "2")
    assert len(down.requests) == 3  # open circuit: primary not even called
    assert evs[0].type == "error" and evs[0].code == "circuit_open" and evs[-1].text == "backup ok"


def test_breaker_half_open_recovery():
    now = [0.0]
    b = CircuitBreaker("p", threshold=2, reset_after_s=10, clock=lambda: now[0])
    b.record_failure()
    b.record_failure()
    with pytest.raises(ProviderError):
        b.before_call()
    now[0] = 11
    b.before_call()  # trial allowed
    assert b.state == BreakerState.HALF_OPEN
    with pytest.raises(ProviderError):
        b.before_call()  # only one trial at a time
    b.record_failure()
    assert b.state == BreakerState.OPEN  # trial failed: open again
    now[0] = 22
    b.before_call()
    b.record_success()
    assert b.state == BreakerState.CLOSED


# ---- state, persistence, concurrency ----------------------------------------------------------------
async def test_idempotent_retry_does_not_rerun_the_turn():
    p = MockProvider([MockTurn("once")])
    conv = bot(p).conversation("u")
    first = await collect(conv, "q", idempotency_key="k1")
    again = await collect(conv, "q", idempotency_key="k1")
    assert len(p.requests) == 1 and again[-1].replayed and again[-1].text == first[-1].text == "once"
    assert sum(m.role == "user" for m in conv.messages) == 1


async def test_double_submit_is_refused():
    p = MockProvider(responder=lambda r: MockTurn("slow reply"), token_delay_s=0.05)
    conv = bot(p).conversation("u")

    async def first():
        return await collect(conv, "one")

    task = asyncio.create_task(first())
    await asyncio.sleep(0.02)
    with pytest.raises(ConversationBusy):
        await collect(conv, "two")
    assert (await task)[-1].text == "slow reply"


async def test_sqlite_persistence_resume_and_conflict(tmp_path):
    db = tmp_path / "c.db"
    a = bot(MockProvider([MockTurn("hi alice")]), store=SQLiteStore(db))
    conv = a.conversation("alice")
    await collect(conv, "hello")
    # "restart": a new client on the same file resumes the conversation
    b = bot(MockProvider([MockTurn("welcome back")]), store=SQLiteStore(db))
    resumed = b.conversation("alice", conv.id)
    assert [m.text for m in resumed.messages] == ["hello", "hi alice"]
    # another user can't open it, and gets the same error as for a missing id
    with pytest.raises(LookupError):
        b.conversation("mallory", conv.id)
    with pytest.raises(LookupError):
        b.conversation("alice", "conv_missing")
    # two writers: the second save from a stale version is rejected
    stale = b.store.get(conv.id)
    await collect(resumed, "still there?")
    stale.messages.append(Message("user", [TextBlock("lost update")]))
    with pytest.raises(ConflictError):
        b.store.save(stale)
    assert a.list_conversations("alice") == [conv.id]


async def test_handoff_silences_the_bot_until_handed_back():
    p = MockProvider([MockTurn(tool_calls=[("escalate_to_human", {"reason": "angry customer"})]),
                      MockTurn("Connecting you now."), MockTurn("Back to the bot.")])
    conv = bot(p).conversation("u")
    evs = await collect(conv, "I want a person")
    assert "handoff" in types(evs) and conv.status == Status.HANDED_OFF
    during = await collect(conv, "hello?")
    assert types(during) == ["handoff", "done"] and len(p.requests) == 2  # model not called
    conv.add_agent_message("Hi, Sam here.", agent="sam")
    await conv.hand_back_to_bot()
    after = await collect(conv, "thanks")
    assert after[-1].text == "Back to the bot."
    texts = [m.text for m in conv.messages]
    assert "hello?" in texts and "Hi, Sam here." in texts


async def test_closed_conversation_rejects_messages():
    conv = bot(MockProvider([MockTurn("x")])).conversation("u")
    await collect(conv, "hi")
    await conv.close()
    with pytest.raises(InvalidTransition):
        await collect(conv, "again")


# ---- hooks & limits ----------------------------------------------------------------------------------
async def test_pii_redaction_before_the_provider():
    p = MockProvider([MockTurn("noted")])
    await collect(bot(p, before_send=[redact_pii]).conversation("u"), "I'm jo@ex.com, card 4242 4242 4242 4242")
    sent = p.requests[0].messages[-1].text
    assert "jo@ex.com" not in sent and "4242" not in sent and "[email]" in sent and "[card]" in sent


async def test_rejecting_hook_stores_nothing():
    def moderate(text, ctx):
        if "badword" in text:
            raise MessageRejected("not allowed")
        return text

    p = MockProvider([MockTurn("x")])
    conv = bot(p, before_send=[moderate]).conversation("u")
    with pytest.raises(MessageRejected):
        await collect(conv, "badword")
    assert conv.messages == [] and p.requests == []


async def test_rate_limit_per_user():
    p = MockProvider(responder=lambda r: MockTurn("ok"))
    client = bot(p, rate_limit=(2, 0.001))
    conv = client.conversation("u")
    await collect(conv, "1")
    await collect(conv, "2")
    with pytest.raises(RateLimited):
        await collect(conv, "3")
    await collect(client.conversation("someone-else"), "1")  # buckets are per user


async def test_broken_event_hook_does_not_break_chat():
    seen = []

    def bad(ev, ctx):
        raise ValueError("analytics bug")

    p = MockProvider([MockTurn("fine")])
    evs = await collect(bot(p, on_event=[bad, lambda ev, ctx: seen.append(ev.type)]).conversation("u"), "hi")
    assert evs[-1].text == "fine" and seen[-1] == "done"


# ---- context window ---------------------------------------------------------------------------------
def _history(turns: int) -> list[Message]:
    msgs = []
    for i in range(turns):
        msgs.append(Message("user", [TextBlock(f"question {i} " + "x" * 200)]))
        msgs.append(Message("assistant", [TextBlock("let me check"), ToolUseBlock(f"t{i}", "lookup_order", {"order_id": str(i)})]))
        msgs.append(Message("user", [ToolResultBlock(f"t{i}", "shipped " + "y" * 200)]))
        msgs.append(Message("assistant", [TextBlock(f"Order {i} shipped.")]))
    return msgs


def test_token_window_keeps_whole_turns():
    msgs = _history(10)
    kept = TokenWindow(max_tokens=400).select(msgs)
    assert 0 < len(kept) < len(msgs)
    assert kept[0].role == "user" and kept[0].text.startswith("question")  # cut at a turn boundary
    uses = {b.id for m in kept for b in m.content if isinstance(b, ToolUseBlock)}
    results = {b.tool_use_id for m in kept for b in m.content if isinstance(b, ToolResultBlock)}
    assert uses == results  # no orphaned tool_use / tool_result


def test_summarizing_window_keeps_early_facts():
    msgs = _history(10)
    kept = SummarizingWindow(max_tokens=400).select(msgs)
    assert "Summary of the earlier conversation" in kept[0].text and "question 0" in kept[0].text


def test_anthropic_conversion():
    msgs = [Message("user", [TextBlock("hi")]),
            Message("assistant", [TextBlock(""), ToolUseBlock("t1", "lookup_order", {"order_id": "1"})]),
            Message("user", [ToolResultBlock("t1", "ok", is_error=False)])]
    out = to_anthropic(msgs)
    assert out[1]["content"] == [{"type": "tool_use", "id": "t1", "name": "lookup_order", "input": {"order_id": "1"}}]
    assert out[2]["content"][0]["type"] == "tool_result"
