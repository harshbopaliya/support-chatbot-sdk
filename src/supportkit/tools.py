"""Tools the assistant can call, declared with a decorator on plain (sync or async) functions.

    @tool(description="Look up an order's status", timeout_s=5)
    async def lookup_order(order_id: str, ctx: ToolContext) -> dict: ...

* The JSON schema comes from the type hints; a `ctx: ToolContext` parameter is injected by the SDK
  (user id, conversation id, metadata from the host app) and hidden from the model, so the model
  can never choose *whose* order it looks up.
* Arguments are validated before the call; bad arguments go back to the model as a tool error it
  can correct. Exceptions and timeouts are also returned as tool errors, never raised into the host.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args, get_origin, get_type_hints

_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object"}


@dataclass
class ToolContext:
    user_id: str
    conversation_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    schema: dict[str, Any]
    timeout_s: float = 10.0
    handoff: bool = False  # calling this tool hands the conversation to a human
    takes_ctx: bool = False

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


def _json_type(ann: Any) -> dict[str, Any]:
    origin = get_origin(ann)
    if origin is list:
        (item,) = get_args(ann) or (str,)
        return {"type": "array", "items": _json_type(item)}
    if origin is Literal:
        return {"type": "string", "enum": list(get_args(ann))}
    if origin is not None and type(None) in get_args(ann):  # Optional[X]
        return _json_type(next(a for a in get_args(ann) if a is not type(None)))
    return {"type": _JSON.get(ann, "string")}


def tool(name: str | None = None, *, description: str = "", timeout_s: float = 10.0,
         handoff: bool = False) -> Callable[[Callable[..., Any]], Tool]:
    def deco(fn: Callable[..., Any]) -> Tool:
        hints = get_type_hints(fn)
        props, required, takes_ctx = {}, [], False
        for pname, p in inspect.signature(fn).parameters.items():
            if hints.get(pname) is ToolContext:
                takes_ctx = True
                continue
            props[pname] = _json_type(hints.get(pname, str))
            if p.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
        return Tool(name or fn.__name__, description or (fn.__doc__ or "").strip(), fn, schema, timeout_s,
                    handoff, takes_ctx)

    return deco


def _check(schema: dict[str, Any], args: dict[str, Any]) -> str | None:
    props = schema["properties"]
    if extra := set(args) - set(props):
        return f"unexpected argument(s): {sorted(extra)}"
    if missing := [r for r in schema["required"] if r not in args]:
        return f"missing argument(s): {missing}"
    py = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
    for k, v in args.items():
        spec = props[k]
        if not isinstance(v, py[spec["type"]]) or (spec["type"] in ("integer", "number") and isinstance(v, bool)):
            return f"argument {k!r} must be {spec['type']}"
        if "enum" in spec and v not in spec["enum"]:
            return f"argument {k!r} must be one of {spec['enum']}"
    return None


@dataclass
class ToolOutcome:
    ok: bool
    output: str
    duration_ms: float


async def run_tool(t: Tool, args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    t0 = time.perf_counter()

    def done(ok: bool, out: str) -> ToolOutcome:
        return ToolOutcome(ok, out[:4000], round((time.perf_counter() - t0) * 1000, 1))

    if problem := _check(t.schema, args):
        return done(False, f"invalid arguments: {problem}")
    kwargs = {**args, **({"ctx": ctx} if t.takes_ctx else {})}
    try:
        async with asyncio.timeout(t.timeout_s):
            if inspect.iscoroutinefunction(t.fn):
                result = await t.fn(**kwargs)
            else:
                result = await asyncio.to_thread(t.fn, **kwargs)
    except TimeoutError:
        return done(False, f"tool timed out after {t.timeout_s}s")
    except Exception as exc:  # returned to the model; the host app is never crashed by a tool
        return done(False, f"tool failed: {type(exc).__name__}: {exc}"[:300])
    return done(True, result if isinstance(result, str) else json.dumps(result, default=str))


@tool(description="Hand the conversation to a human support agent. Use when the user asks for a human, "
                  "is upset after two attempts, or the request needs account changes you cannot make.",
      handoff=True)
def escalate_to_human(reason: str) -> str:
    return "A human agent has been notified and will join shortly."
