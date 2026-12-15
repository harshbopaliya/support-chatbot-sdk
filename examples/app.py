"""Example host app: a FastAPI backend that embeds supportkit and streams events over SSE.

    uvicorn examples.app:app --port 8020        # open http://localhost:8020

Uses Claude when ANTHROPIC_API_KEY is set, otherwise the rule-based mock "model".
The user id comes from the host app's auth (a header here, for the demo), never from the client body.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from supportkit import ChatClient, ConversationBusy, RateLimited, SQLiteStore, ToolContext, redact_pii, tool
from supportkit.providers.mock import MockProvider, support_demo_responder

ORDERS = {"1042": ("u_demo", "shipped", "arrives Thursday"), "1043": ("u_other", "pending", "packing")}


@tool(description="Look up the status of one of the current user's orders by order number.", timeout_s=5)
def lookup_order(order_id: str, ctx: ToolContext) -> dict:
    owner, status, eta = ORDERS.get(order_id, (None, None, None))
    if owner != ctx.user_id:  # the tool scopes by the authenticated user, not by what the model asked
        raise LookupError(f"no order {order_id} on this account")
    return {"order_id": order_id, "status": status, "eta": eta}


def build_client() -> ChatClient:
    if os.environ.get("ANTHROPIC_API_KEY"):
        from supportkit.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider("claude-opus-5-5")
    else:
        provider = MockProvider(responder=support_demo_responder, token_delay_s=0.02)
    return ChatClient(provider, system="You are the support assistant for Trailhead Gear. Be brief and friendly.",
                      tools=[lookup_order], store=SQLiteStore(os.environ.get("CHAT_DB", Path(__file__).with_name("chats.db"))),
                      before_send=[redact_pii])


app = FastAPI(title="supportkit example")
bot = build_client()


class ChatIn(BaseModel):
    message: str
    conversation_id: str | None = None
    idempotency_key: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).with_name("widget.html"))


@app.post("/chat")
async def chat(body: ChatIn, x_user_id: str = Header(default="u_demo")) -> StreamingResponse:
    try:
        conv = bot.conversation(x_user_id, body.conversation_id)
    except LookupError:
        raise HTTPException(404, "conversation not found") from None

    async def events():
        yield f"event: conversation\ndata: {json.dumps({'id': conv.id})}\n\n"
        try:
            async for ev in conv.stream(body.message, idempotency_key=body.idempotency_key):
                yield f"event: {ev.type}\ndata: {json.dumps(ev.to_dict())}\n\n"
        except (ConversationBusy, RateLimited) as exc:
            yield f"event: error\ndata: {json.dumps({'code': type(exc).__name__, 'message': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/conversations/{conversation_id}")
def history(conversation_id: str, x_user_id: str = Header(default="u_demo")) -> dict:
    try:
        conv = bot.conversation(x_user_id, conversation_id)
    except LookupError:
        raise HTTPException(404, "conversation not found") from None
    return {"id": conv.id, "status": conv.status.value,
            "messages": [{"role": m.role, "text": m.text} for m in conv.messages if m.text]}
