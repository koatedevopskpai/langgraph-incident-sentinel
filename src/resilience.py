"""Timeouts, bounded retries and explicit stop reasons for the LLM call.

The synthesizer is the one step that calls an external model. Without limits a hung call
stalls the webhook, and an error (rate limit, outage, bad key) crashes the graph and leaves
the incident parked at a failed step with nobody told. This module gives every call:

* a hard per-attempt timeout (``asyncio.wait_for``),
* a small, bounded number of attempts with exponential backoff and full jitter, only for
  failures that can plausibly succeed on retry (timeouts, connection errors, HTTP 408,
  429 and 5xx),
* a typed outcome, ``LlmStopped``, carrying a stable ``reason`` the graph turns into an
  explicit terminal state instead of a crash.

Messages from the provider are never kept: they can contain request details, so only the
exception type and HTTP status are logged, and the stop reason is a fixed identifier.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
from collections.abc import Awaitable, Callable, Mapping
from typing import TypeVar

T = TypeVar("T")

TIMEOUT_ENV = "SENTINEL_LLM_TIMEOUT_SECONDS"
ATTEMPTS_ENV = "SENTINEL_LLM_MAX_ATTEMPTS"
DEFAULT_TIMEOUT_SECONDS = 20
DEFAULT_MAX_ATTEMPTS = 3
TIMEOUT_RANGE = (1, 120)
ATTEMPTS_RANGE = (1, 5)

BASE_DELAY_SECONDS = 1.0
MAX_DELAY_SECONDS = 8.0

# Stable identifiers: stored in the incident state and shown to callers.
LLM_UNAVAILABLE = "llm_unavailable"  # transient failures persisted through every attempt
LLM_ERROR = "llm_error"  # a failure retrying cannot fix (bad key, invalid request, ...)

RETRYABLE_STATUS = frozenset({408, 429}) | frozenset(range(500, 600))

resilience_log = logging.getLogger("sentinel.audit")


class LlmConfigError(ValueError):
    """The configured LLM limits are not usable. Stops the service at startup."""


class LlmStopped(RuntimeError):
    """The model could not be used. ``reason`` is one of the stable identifiers above."""

    def __init__(self, reason: str, attempts: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.attempts = attempts


def _bounded_int(raw: str | None, default: int, bounds: tuple[int, int], name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise LlmConfigError(f"{name} must be a whole number") from None  # never echo it
    low, high = bounds
    if not low <= value <= high:
        raise LlmConfigError(f"{name} must be between {low} and {high}")
    return value


def timeout_from_env(environ: Mapping[str, str] | None = None) -> int:
    source = os.environ if environ is None else environ
    return _bounded_int(source.get(TIMEOUT_ENV), DEFAULT_TIMEOUT_SECONDS, TIMEOUT_RANGE, TIMEOUT_ENV)


def attempts_from_env(environ: Mapping[str, str] | None = None) -> int:
    source = os.environ if environ is None else environ
    return _bounded_int(
        source.get(ATTEMPTS_ENV), DEFAULT_MAX_ATTEMPTS, ATTEMPTS_RANGE, ATTEMPTS_ENV
    )


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def is_retryable(exc: BaseException) -> bool:
    """True for failures that may succeed on another attempt."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    status = _status_code(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    # Provider SDKs raise connection/timeout errors without an HTTP status.
    try:
        import openai
    except ImportError:  # pragma: no cover - openai ships with langchain-openai
        return False
    return isinstance(exc, openai.APIConnectionError)  # includes APITimeoutError


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def backoff_delay(attempt: int, rng: Callable[[], float] = random.random) -> float:
    """Full-jitter exponential backoff after failed attempt number ``attempt`` (1-based)."""
    ceiling = min(MAX_DELAY_SECONDS, BASE_DELAY_SECONDS * (2 ** (attempt - 1)))
    return ceiling * rng()


async def call_with_retries(
    make_call: Callable[[], Awaitable[T]],
    *,
    timeout: float,
    max_attempts: int,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    rng: Callable[[], float] = random.random,
) -> T:
    """Run ``make_call()`` with a per-attempt timeout and bounded retries.

    Returns its result, or raises ``LlmStopped`` once it gives up. ``make_call`` is invoked
    afresh for each attempt, so it must build a new awaitable each time.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return await asyncio.wait_for(make_call(), timeout=timeout)
        except Exception as exc:
            retryable = is_retryable(exc)
            # Type and status only: provider messages may carry request details.
            resilience_log.warning(
                "llm_call_failed attempt=%d/%d type=%s status=%s retryable=%s",
                attempt,
                max_attempts,
                type(exc).__name__,
                _status_code(exc),
                retryable,
            )
            if not retryable:
                raise LlmStopped(LLM_ERROR, attempt) from None
            if attempt == max_attempts:
                raise LlmStopped(LLM_UNAVAILABLE, attempt) from None
            await (sleep or _sleep)(backoff_delay(attempt, rng))
    raise LlmStopped(LLM_UNAVAILABLE, max_attempts)  # pragma: no cover - max_attempts < 1
