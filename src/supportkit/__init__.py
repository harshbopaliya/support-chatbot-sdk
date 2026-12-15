"""supportkit: embed a support chat assistant in your app."""

from .client import ChatClient, redact_pii
from .context import SummarizingWindow, TokenWindow
from .errors import (
    CircuitOpenError,
    ConflictError,
    ConversationBusy,
    InvalidTransition,
    MessageRejected,
    ProviderError,
    RateLimited,
    SupportKitError,
)
from .providers.base import Provider, ProviderRequest
from .providers.mock import MockProvider, MockTurn
from .resilience import RetryPolicy
from .store import InMemoryStore, SQLiteStore
from .tools import ToolContext, tool
from .types import (
    ErrorEvent,
    Handoff,
    MessageComplete,
    Retrying,
    Status,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
)

__all__ = [
    "ChatClient",
    "CircuitOpenError",
    "ConflictError",
    "ConversationBusy",
    "ErrorEvent",
    "Handoff",
    "InMemoryStore",
    "InvalidTransition",
    "MessageComplete",
    "MessageRejected",
    "MockProvider",
    "MockTurn",
    "Provider",
    "ProviderError",
    "ProviderRequest",
    "RateLimited",
    "RetryPolicy",
    "Retrying",
    "SQLiteStore",
    "Status",
    "SummarizingWindow",
    "SupportKitError",
    "TextDelta",
    "TokenWindow",
    "ToolCallFinished",
    "ToolCallStarted",
    "ToolContext",
    "redact_pii",
    "tool",
]
