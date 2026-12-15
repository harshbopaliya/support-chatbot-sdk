class SupportKitError(Exception):
    """Base class for everything the SDK raises."""


class ProviderError(SupportKitError):
    def __init__(self, message: str, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class CircuitOpenError(ProviderError):
    def __init__(self, provider: str, retry_in_s: float):
        super().__init__(f"circuit open for {provider}; retry in {retry_in_s:.1f}s", retryable=False)
        self.retry_in_s = retry_in_s


class ConflictError(SupportKitError):
    """Another writer saved the conversation first (two tabs, two workers). Reload and retry."""


class InvalidTransition(SupportKitError):
    pass


class ConversationBusy(SupportKitError):
    """A response is already being generated for this conversation."""


class RateLimited(SupportKitError):
    def __init__(self, retry_after_s: float):
        super().__init__(f"rate limited; retry after {retry_after_s:.1f}s")
        self.retry_after_s = retry_after_s


class MessageRejected(SupportKitError):
    """A before-send hook (moderation, PII policy) refused the user's message."""
