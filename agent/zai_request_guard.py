"""Per-process request guard for Z.AI GLM Coding Plan.

Z.AI's Coding endpoint can return ambiguous HTTP 429 errors for two different
conditions:

* code 1305: "service temporarily overloaded" (sometimes content-policy-like,
  sometimes admission/concurrency pressure)
* code 1302: "Rate limit reached for requests" (observed under concurrent
  request bursts)

A Hermes Desktop/Gateway runtime can run multiple sessions, background review,
auxiliary calls, and subagents in the same process.  This module provides a
small provider-gated semaphore plus a short cooldown after fast 429s so those
sessions don't stampede the same Z.AI key.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
from typing import Any, Iterator


_DEFAULT_MAX_CONCURRENT = 10
_DEFAULT_COOLDOWN_SECONDS = 60.0
_FAST_FAILURE_SECONDS = 1.25

_lock = threading.Lock()
_sem: threading.BoundedSemaphore | None = None
_sem_size: int | None = None
_cooldown_until = 0.0


class ZaiCooldownActive(RuntimeError):
    """Raised before a request when the Z.AI fast-429 cooldown is active."""

    def __init__(self, remaining: float):
        self.remaining = max(0.0, remaining)
        super().__init__(
            f"Z.AI request cooldown active after recent 429; retry in {self.remaining:.1f}s"
        )


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def is_zai_provider(agent: Any) -> bool:
    """Return True when an agent is currently routed to the Z.AI provider."""
    return (getattr(agent, "provider", None) or "").strip().lower() == "zai"


def _max_concurrent() -> int:
    return max(1, _env_int("HERMES_ZAI_MAX_CONCURRENT_REQUESTS", _DEFAULT_MAX_CONCURRENT))


def _cooldown_seconds() -> float:
    return max(0.0, _env_float("HERMES_ZAI_429_COOLDOWN_SECONDS", _DEFAULT_COOLDOWN_SECONDS))


def _semaphore() -> threading.BoundedSemaphore:
    global _sem, _sem_size
    size = _max_concurrent()
    with _lock:
        if _sem is None or _sem_size != size:
            _sem = threading.BoundedSemaphore(size)
            _sem_size = size
        return _sem


def zai_request_cooldown_remaining() -> float:
    """Return remaining cooldown seconds, or 0 when inactive."""
    with _lock:
        remaining = _cooldown_until - time.time()
    return max(0.0, remaining)


def clear_zai_request_cooldown() -> None:
    """Clear process-local cooldown state (test helper / manual recovery)."""
    global _cooldown_until
    with _lock:
        _cooldown_until = 0.0


def _looks_like_zai_429(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "429" in text
        or "rate limit" in text
        or "temporarily overloaded" in text
        or '"code":"1305"' in text
        or "code 1305" in text
        or '"code":"1302"' in text
        or "code 1302" in text
    )


def record_zai_request_failure(exc: BaseException, *, elapsed: float) -> None:
    """Record a short provider cooldown after a fast Z.AI 429-like failure.

    Fast failures are the admission/content-filter shape.  Slow failures are
    allowed to flow through normal retry/fallback handling without poisoning the
    whole process.
    """
    global _cooldown_until
    if elapsed > _FAST_FAILURE_SECONDS:
        return
    if not _looks_like_zai_429(exc):
        return
    cooldown = _cooldown_seconds()
    if cooldown <= 0:
        return
    until = time.time() + cooldown
    with _lock:
        if until > _cooldown_until:
            _cooldown_until = until


@contextmanager
def zai_request_guard(agent: Any) -> Iterator[None]:
    """Throttle outbound Z.AI requests for the current process.

    Non-Z.AI providers pass through untouched.  For Z.AI, first honor a recent
    fast-429 cooldown, then acquire a bounded semaphore before letting the
    request proceed.
    """
    if not is_zai_provider(agent):
        yield
        return

    remaining = zai_request_cooldown_remaining()
    if remaining > 0:
        raise ZaiCooldownActive(remaining)

    sem = _semaphore()
    sem.acquire()
    try:
        yield
    finally:
        sem.release()
