"""Rate limiting implementation."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from fastagentic.sdk.exceptions import FastAgenticError


class RateLimitExceeded(FastAgenticError):
    """Raised when rate limit is exceeded."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        limit: int | None = None,
        window_seconds: int | None = None,
        retry_after: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        details = details or {}
        if limit is not None:
            details["limit"] = limit
        if window_seconds is not None:
            details["window_seconds"] = window_seconds
        if retry_after is not None:
            details["retry_after"] = retry_after
        super().__init__(message, status_code=429, details=details)
        self.limit = limit
        self.window_seconds = window_seconds
        self.retry_after = retry_after


@dataclass
class RateLimit:
    """Simple rate limiter.

    Limits requests per minute (RPM) and/or tokens per minute (TPM)
    with optional per-user/tenant scoping.

    Example:
        rate_limit = RateLimit(
            rpm=60,
            tpm=100000,
            by="user",  # or "tenant", "ip", "global"
        )

        @agent_endpoint(path="/analyze")
        async def analyze(text: str, user_id: str) -> str:
            await rate_limit.check_request(user_id)
            return await call_llm(text)
    """

    rpm: int | None = None  # Requests per minute
    tpm: int | None = None  # Tokens per minute
    by: str = "global"  # "global", "user", "tenant", "ip"
    window_seconds: int = 60

    _SWEEP_INTERVAL: int = 1000

    # Internal state
    _request_counts: dict[str, list[float]] = field(default_factory=dict, init=False)
    _token_counts: dict[str, list[tuple[float, int]]] = field(default_factory=dict, init=False)
    _calls_since_sweep: int = field(default=0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def _get_key(self, identifier: str | None = None) -> str:
        """Get the rate limit key based on scope."""
        if self.by == "global":
            return "global"
        return identifier or "unknown"

    def _clean_old_entries(
        self,
        entries: list[Any],
        window_seconds: int,
        now: float | None = None,
    ) -> list[Any]:
        """Remove entries outside the window."""
        current = time.monotonic() if now is None else now
        cutoff = current - window_seconds
        return [e for e in entries if (e[0] if isinstance(e, tuple) else e) > cutoff]

    def _trim_request_key(self, key: str, now: float) -> list[float]:
        """Trim expired request timestamps for a key and evict if empty."""
        entries = self._request_counts.get(key)
        if entries is None:
            return []
        trimmed = self._clean_old_entries(entries, self.window_seconds, now)
        if trimmed:
            self._request_counts[key] = trimmed
        else:
            self._request_counts.pop(key, None)
        return trimmed

    def _trim_token_key(self, key: str, now: float) -> list[tuple[float, int]]:
        """Trim expired token entries for a key and evict if empty."""
        entries = self._token_counts.get(key)
        if entries is None:
            return []
        trimmed = self._clean_old_entries(entries, self.window_seconds, now)
        if trimmed:
            self._token_counts[key] = trimmed
        else:
            self._token_counts.pop(key, None)
        return trimmed

    def _sweep_expired(self, now: float) -> None:
        """Trim and evict expired entries across all keys."""
        for key in list(self._request_counts):
            self._trim_request_key(key, now)
        for key in list(self._token_counts):
            self._trim_token_key(key, now)

    def _maybe_sweep(self, now: float) -> None:
        """Periodically sweep all keys so idle identifiers are evicted."""
        if self._calls_since_sweep >= self._SWEEP_INTERVAL:
            self._sweep_expired(now)
            self._calls_since_sweep = 0
        self._calls_since_sweep += 1

    async def check_request(
        self,
        identifier: str | None = None,
    ) -> bool:
        """Check if a request is allowed.

        Args:
            identifier: User/tenant/IP identifier (based on 'by' setting)

        Returns:
            True if request is allowed

        Raises:
            RateLimitError: If rate limit exceeded
        """
        if self.rpm is None:
            return True

        key = self._get_key(identifier)

        async with self._lock:
            now = time.monotonic()
            self._maybe_sweep(now)

            # Clean old entries and evict empty bucket
            entries = self._trim_request_key(key, now)

            # Check limit
            if len(entries) >= self.rpm:
                # Calculate retry after
                if entries:
                    oldest = entries[0]
                    retry_after = oldest + self.window_seconds - now
                else:
                    retry_after = self.window_seconds

                raise RateLimitExceeded(
                    f"Rate limit exceeded: {self.rpm} requests per {self.window_seconds}s",
                    limit=self.rpm,
                    window_seconds=self.window_seconds,
                    retry_after=max(0, retry_after),
                )

            # Record request
            self._request_counts.setdefault(key, []).append(now)
            return True

    async def check_tokens(
        self,
        token_count: int,
        identifier: str | None = None,
    ) -> bool:
        """Check if tokens are allowed.

        Args:
            token_count: Number of tokens to check
            identifier: User/tenant/IP identifier

        Returns:
            True if tokens are allowed

        Raises:
            RateLimitError: If token limit exceeded
        """
        if self.tpm is None:
            return True

        key = self._get_key(identifier)

        async with self._lock:
            now = time.monotonic()
            self._maybe_sweep(now)

            # Clean old entries and evict empty bucket
            entries = self._trim_token_key(key, now)

            # Sum current tokens
            current_tokens = sum(c for _, c in entries)

            if current_tokens + token_count > self.tpm:
                # Calculate retry after
                if entries:
                    oldest = entries[0][0]
                    retry_after = oldest + self.window_seconds - now
                else:
                    retry_after = self.window_seconds

                raise RateLimitExceeded(
                    f"Token rate limit exceeded: {self.tpm} tokens per {self.window_seconds}s",
                    limit=self.tpm,
                    window_seconds=self.window_seconds,
                    retry_after=max(0, retry_after),
                )

            # Record tokens
            self._token_counts.setdefault(key, []).append((now, token_count))
            return True

    async def record_tokens(
        self,
        token_count: int,
        identifier: str | None = None,
    ) -> None:
        """Record token usage after a request.

        Use this when you don't know token count upfront.

        Args:
            token_count: Number of tokens used
            identifier: User/tenant/IP identifier
        """
        if self.tpm is None:
            return

        key = self._get_key(identifier)

        async with self._lock:
            now = time.monotonic()
            self._maybe_sweep(now)
            self._trim_token_key(key, now)
            self._token_counts.setdefault(key, []).append((now, token_count))

    def get_usage(
        self,
        identifier: str | None = None,
    ) -> dict[str, Any]:
        """Get current usage statistics.

        Args:
            identifier: User/tenant/IP identifier

        Returns:
            Dict with current usage stats
        """
        key = self._get_key(identifier)
        now = time.monotonic()

        # Clean, evict empty buckets, and count
        requests = self._trim_request_key(key, now)
        token_entries = self._trim_token_key(key, now)
        tokens = sum(c for _, c in token_entries)

        return {
            "requests": len(requests),
            "requests_limit": self.rpm,
            "tokens": tokens,
            "tokens_limit": self.tpm,
            "window_seconds": self.window_seconds,
        }

    def reset(self, identifier: str | None = None) -> None:
        """Reset rate limit counters.

        Args:
            identifier: User/tenant/IP identifier (None resets all)
        """
        if identifier is None:
            self._request_counts.clear()
            self._token_counts.clear()
            self._calls_since_sweep = 0
        else:
            key = self._get_key(identifier)
            self._request_counts.pop(key, None)
            self._token_counts.pop(key, None)
