"""Retry policy, circuit breaker and a per-user token bucket."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from .errors import CircuitOpenError, RateLimited


@dataclass
class RetryPolicy:
    max_attempts: int = 3  # per provider
    base_delay_s: float = 0.25
    max_delay_s: float = 4.0
    first_token_timeout_s: float = 15.0  # nothing at all from the provider for this long → retry
    idle_timeout_s: float = 20.0  # stream stalls between chunks
    total_timeout_s: float = 90.0  # one generation, end to end

    def delay(self, attempt: int) -> float:
        d = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return d * random.uniform(0.5, 1.0)  # jitter: clients that failed together don't retry together


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Stop hammering a provider that is down: after `threshold` consecutive failures, fail fast for
    `reset_after_s`, then let one trial request through (half-open)."""

    def __init__(self, name: str, threshold: int = 5, reset_after_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.name, self.threshold, self.reset_after_s, self.clock = name, threshold, reset_after_s, clock
        self.state = BreakerState.CLOSED
        self.failures = 0
        self.opened_at = 0.0
        self._trial_in_flight = False

    def before_call(self) -> None:
        if self.state == BreakerState.OPEN:
            waited = self.clock() - self.opened_at
            if waited < self.reset_after_s:
                raise CircuitOpenError(self.name, self.reset_after_s - waited)
            self.state = BreakerState.HALF_OPEN
        if self.state == BreakerState.HALF_OPEN:
            if self._trial_in_flight:
                raise CircuitOpenError(self.name, 0.0)
            self._trial_in_flight = True

    def record_success(self) -> None:
        self.state, self.failures, self._trial_in_flight = BreakerState.CLOSED, 0, False

    def record_failure(self) -> None:
        self._trial_in_flight = False
        self.failures += 1
        if self.state == BreakerState.HALF_OPEN or self.failures >= self.threshold:
            self.state, self.opened_at = BreakerState.OPEN, self.clock()


class TokenBucket:
    def __init__(self, burst: int, per_s: float, clock: Callable[[], float] = time.monotonic):
        self.burst, self.per_s, self.clock = burst, per_s, clock
        self.buckets: dict[str, tuple[float, float]] = {}

    def take(self, key: str) -> None:
        now = self.clock()
        tokens, last = self.buckets.get(key, (float(self.burst), now))
        tokens = min(self.burst, tokens + (now - last) * self.per_s)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            raise RateLimited((1 - tokens) / self.per_s)
        self.buckets[key] = (tokens - 1, now)
