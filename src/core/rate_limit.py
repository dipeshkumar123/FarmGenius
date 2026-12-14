"""In-memory sliding-window rate limiting.

Documented limitation: the limiter is per-process.  Multi-instance
deployments should put a shared limiter (Redis/gateway) in front of the API;
``RATE_LIMIT_ENABLED`` keeps this switchable for such setups.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from src.core.config import get_settings
from src.core.errors import error_response

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60

#: Requests allowed per 60 s window, per client IP, per route bucket.
DEFAULT_LIMITS: dict[str, int] = {
    "auth": 10,
    "otp": 5,
    "chat": 30,
    "disease": 20,
    "translate": 30,
    "default": 120,
}

#: Health checks are exempt so orchestration probes never get throttled.
_EXEMPT_PATHS = {"/api/health"}

_ENV_OVERRIDES = {
    "auth": "RATE_LIMIT_AUTH_PER_MIN",
    "otp": "RATE_LIMIT_OTP_PER_MIN",
    "chat": "RATE_LIMIT_CHAT_PER_MIN",
    "disease": "RATE_LIMIT_DISEASE_PER_MIN",
    "translate": "RATE_LIMIT_TRANSLATE_PER_MIN",
    "default": "RATE_LIMIT_DEFAULT_PER_MIN",
}


def classify_route(path: str) -> str:
    """Map a request path to a rate-limit bucket."""
    if path.startswith("/api/auth"):
        if path.endswith(("/send-otp", "/verify-otp")) or "/password-reset/" in path:
            return "otp"
        return "auth"
    if path.startswith("/api/chat"):
        return "chat"
    if path.startswith("/api/diseases"):
        return "disease"
    if path.startswith("/api/translate"):
        return "translate"
    return "default"


def _limit_for(bucket: str) -> int:
    """Read the limit dynamically so tests/ops can tune it without a restart."""
    env_name = _ENV_OVERRIDES.get(bucket)
    raw = os.getenv(env_name) if env_name else None
    if raw is not None and str(raw).strip():
        try:
            return max(1, int(str(raw).strip()))
        except ValueError:
            pass
    return DEFAULT_LIMITS.get(bucket, DEFAULT_LIMITS["default"])


def _limit_enabled() -> bool:
    raw = os.getenv("RATE_LIMIT_ENABLED")
    if raw is not None and str(raw).strip():
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    return get_settings().rate_limit_enabled


class SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window counter."""

    def __init__(self, window_seconds: int = WINDOW_SECONDS) -> None:
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, now: float | None = None) -> tuple[bool, int, int]:
        """Record a hit.

        Returns ``(allowed, remaining, retry_after_seconds)``.
        """
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= limit:
                retry_after = max(1, math.ceil(events[0] + self.window_seconds - current))
                return False, 0, retry_after
            events.append(current)
            remaining = max(0, limit - len(events))
            if len(self._events) > 10_000:
                self._prune(cutoff)
            return True, remaining, 0

    def _prune(self, cutoff: float) -> None:
        stale = [key for key, events in self._events.items() if not events or events[-1] <= cutoff]
        for key in stale:
            self._events.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


limiter = SlidingWindowLimiter()


def reset_rate_limits() -> None:
    """Clear all counters (tests / process restarts)."""
    limiter.reset()


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce the per-route sliding window and return 429 when exceeded."""

    async def dispatch(self, request: Request, call_next) -> Response:
        if not _limit_enabled() or request.url.path in _EXEMPT_PATHS:
            return await call_next(request)

        bucket = classify_route(request.url.path)
        limit = _limit_for(bucket)
        client = _client_ip(request)
        allowed, remaining, retry_after = limiter.hit(f"{client}:{bucket}", limit)
        if not allowed:
            logger.warning(
                "Rate limit exceeded path=%s ip=%s bucket=%s request_id=%s",
                request.url.path,
                client,
                bucket,
                getattr(request.state, "request_id", "-"),
            )
            return error_response(
                request,
                429,
                "rate_limited",
                "Too many requests. Please slow down and try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
