"""Provider-neutral message model and the event stream the SDK emits to the host app."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal

# ---- messages (what is stored and sent to providers) ----------------------------------------


@dataclass
class TextBlock:
    text: str
    type: Literal["text"] = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: Literal["tool_use"] = "tool_use"


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


Block = TextBlock | ToolUseBlock | ToolResultBlock
_BLOCKS = {"text": TextBlock, "tool_use": ToolUseBlock, "tool_result": ToolResultBlock}


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: list[Block]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)  # e.g. {"degraded": true, "provider": "..."}

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Message:
        blocks = [_BLOCKS[b["type"]](**{k: v for k, v in b.items() if k != "type"}) for b in d["content"]]
        return cls(role=d["role"], content=blocks, id=d["id"], created_at=d["created_at"], meta=d.get("meta", {}))


class Status(StrEnum):
    ACTIVE = "active"  # idle, ready for the next user message
    RESPONDING = "responding"  # model is generating
    RUNNING_TOOLS = "running_tools"
    HANDED_OFF = "handed_off"  # a human agent owns the conversation now; the bot stays quiet
    CLOSED = "closed"


TRANSITIONS: dict[Status, set[Status]] = {
    Status.ACTIVE: {Status.RESPONDING, Status.HANDED_OFF, Status.CLOSED},
    Status.RESPONDING: {Status.RUNNING_TOOLS, Status.ACTIVE, Status.HANDED_OFF},
    Status.RUNNING_TOOLS: {Status.RESPONDING, Status.HANDED_OFF, Status.ACTIVE},
    Status.HANDED_OFF: {Status.ACTIVE, Status.CLOSED},  # a human can hand it back
    Status.CLOSED: set(),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __iadd__(self, other: Usage) -> Usage:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        return self


# ---- events (what the host app consumes) ------------------------------------------------------


@dataclass
class Event:
    type: str = field(init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TextDelta(Event):
    text: str

    def __post_init__(self) -> None:
        self.type = "text"


@dataclass
class ToolCallStarted(Event):
    id: str
    name: str
    input: dict[str, Any]

    def __post_init__(self) -> None:
        self.type = "tool_call"


@dataclass
class ToolCallFinished(Event):
    id: str
    name: str
    ok: bool
    output: str
    duration_ms: float

    def __post_init__(self) -> None:
        self.type = "tool_result"


@dataclass
class Retrying(Event):
    """The provider failed mid-answer; text emitted since the last `MessageStart` must be discarded."""

    attempt: int
    reason: str
    discard_partial: bool

    def __post_init__(self) -> None:
        self.type = "retrying"


@dataclass
class Handoff(Event):
    reason: str

    def __post_init__(self) -> None:
        self.type = "handoff"


@dataclass
class ErrorEvent(Event):
    code: str
    message: str
    recoverable: bool

    def __post_init__(self) -> None:
        self.type = "error"


@dataclass
class MessageComplete(Event):
    message_id: str
    text: str
    usage: dict[str, int]
    provider: str
    degraded: bool = False
    replayed: bool = False

    def __post_init__(self) -> None:
        self.type = "done"
