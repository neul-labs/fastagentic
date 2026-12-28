"""Tests for retry, timeout, and circuit_breaker options on agent_endpoint."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fastagentic import App
from fastagentic.decorators import agent_endpoint, reset_registries
from fastagentic.hooks import Hook, HookContext, HookResult
from fastagentic.hooks.base import reset_hooks
from fastagentic.reliability import CircuitBreaker, CircuitState, RetryPolicy, Timeout
from fastagentic.types import StreamEvent, StreamEventType


@pytest.fixture(autouse=True)
def _clean_registries():
    reset_registries()
    reset_hooks()
    yield
    reset_registries()
    reset_hooks()


class _RetryRecorder(Hook):
    def __init__(self) -> None:
        self.attempts: list[int] = []

    async def on_retry(self, ctx: HookContext) -> HookResult:
        self.attempts.append(ctx.retry_count)
        return HookResult.proceed()


class _FlakyRunnable:
    def __init__(self, fail_times: int, message: str = "rate_limit error") -> None:
        self.fail_times = fail_times
        self.message = message
        self.calls = 0

    async def invoke(self, payload: Any, ctx: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(self.message)
        return {"ok": True, "calls": self.calls}


def test_agent_endpoint_retries_then_succeeds_and_dispatches_on_retry():
    runnable = _FlakyRunnable(fail_times=2)
    recorder = _RetryRecorder()

    @agent_endpoint(
        path="/retry-ok",
        runnable=runnable,
        retry=RetryPolicy(max_attempts=3, initial_delay_ms=1, jitter=False),
    )
    async def retry_ok(body: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
        return {}

    app = App(hooks=[recorder])
    with TestClient(app.fastapi) as client:
        resp = client.post("/retry-ok", json={"q": "hi"})

    assert resp.status_code == 200
    assert resp.json() == {"result": {"ok": True, "calls": 3}}
    assert recorder.attempts == [1, 2]


def test_agent_endpoint_retry_exhausted_returns_502():
    runnable = _FlakyRunnable(fail_times=5)

    @agent_endpoint(
        path="/retry-fail",
        runnable=runnable,
        retry=RetryPolicy(max_attempts=2, initial_delay_ms=1, jitter=False),
    )
    async def retry_fail(body: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        resp = client.post("/retry-fail", json={})

    assert resp.status_code == 502
    assert resp.json()["attempts"] == 2
    assert runnable.calls == 2


def test_agent_endpoint_timeout_returns_504():
    class SlowRunnable:
        async def invoke(self, payload: Any, ctx: Any) -> dict[str, Any]:
            await asyncio.sleep(0.5)
            return {"ok": True}

    @agent_endpoint(
        path="/slow",
        runnable=SlowRunnable(),
        timeout=Timeout(total_ms=30),
    )
    async def slow(body: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        resp = client.post("/slow", json={})

    assert resp.status_code == 504


def test_agent_endpoint_circuit_breaker_opens_and_returns_503():
    runnable = _FlakyRunnable(fail_times=10, message="server_error 500")
    breaker = CircuitBreaker(failure_threshold=2, failure_window_ms=60_000, reset_timeout_ms=60_000)

    @agent_endpoint(
        path="/guarded",
        runnable=runnable,
        circuit_breaker=breaker,
    )
    async def guarded(body: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        assert client.post("/guarded", json={}).status_code == 500
        assert client.post("/guarded", json={}).status_code == 500
        assert breaker.state == CircuitState.OPEN
        calls_when_opened = runnable.calls

        third = client.post("/guarded", json={})
        assert third.status_code == 503
        assert runnable.calls == calls_when_opened


def test_agent_endpoint_circuit_breaker_wraps_retry():
    runnable = _FlakyRunnable(fail_times=10, message="server_error 500")
    breaker = CircuitBreaker(failure_threshold=2, failure_window_ms=60_000, reset_timeout_ms=60_000)

    @agent_endpoint(
        path="/combo",
        runnable=runnable,
        circuit_breaker=breaker,
        retry=RetryPolicy(max_attempts=2, initial_delay_ms=1, jitter=False),
    )
    async def combo(body: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        first = client.post("/combo", json={})
        assert first.status_code == 502
        # Retry exhaustion counts as one failure on the outer circuit breaker.
        assert breaker.state == CircuitState.CLOSED
        second = client.post("/combo", json={})
        assert second.status_code == 502
        assert breaker.state == CircuitState.OPEN
        third = client.post("/combo", json={})
        assert third.status_code == 503
        assert runnable.calls == 4


def test_streaming_endpoint_applies_timeout_and_breaker_without_retry():
    calls = 0

    class FailingStreamRunnable:
        async def stream(self, payload: Any, ctx: Any) -> AsyncIterator[StreamEvent]:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.2)
            yield StreamEvent(type=StreamEventType.TOKEN, data={"text": "late"})

    breaker = CircuitBreaker(failure_threshold=1, failure_window_ms=60_000, reset_timeout_ms=60_000)
    recorder = _RetryRecorder()

    @agent_endpoint(
        path="/stream-guarded",
        runnable=FailingStreamRunnable(),
        stream=True,
        retry=RetryPolicy(max_attempts=3, initial_delay_ms=1, jitter=False),
        timeout=Timeout(total_ms=30),
        circuit_breaker=breaker,
    )
    async def stream_guarded(body: dict[str, Any], ctx: Any = None) -> dict[str, Any]:
        return {}

    app = App(hooks=[recorder])
    with TestClient(app.fastapi) as client:
        first = client.post("/stream-guarded", json={})
        assert first.status_code == 200
        assert "event: error" in first.text
        assert "timed out" in first.text
        assert calls == 1
        assert recorder.attempts == []
        assert breaker.state == CircuitState.OPEN

        second = client.post("/stream-guarded", json={})
        assert second.status_code == 503
        assert calls == 1
