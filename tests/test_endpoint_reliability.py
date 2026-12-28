"""Tests for retry, timeout, and circuit_breaker options on @agent_endpoint."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fastagentic import App, agent_endpoint
from fastagentic.decorators import reset_registries
from fastagentic.hooks.base import Hook, HookContext, HookResult, reset_hooks
from fastagentic.reliability import CircuitBreaker, CircuitState, RetryPolicy, Timeout
from fastagentic.types import StreamEvent, StreamEventType


@pytest.fixture(autouse=True)
def _clean_registries():
    reset_registries()
    reset_hooks()
    yield
    reset_registries()
    reset_hooks()


class _FakeRunnable:
    def __init__(self, fn):
        self._fn = fn

    async def invoke(self, body: Any, ctx: Any) -> dict[str, Any]:
        return await self._fn(body, ctx)


class _RetryRecorder(Hook):
    def __init__(self) -> None:
        self.events: list[tuple[int, str, int | None]] = []

    async def on_retry(self, ctx: HookContext) -> HookResult:
        self.events.append((ctx.retry_count, str(ctx.error), ctx.metadata.get("next_delay_ms")))
        return HookResult.proceed()


def test_retry_succeeds_after_two_failures_and_dispatches_on_retry():
    attempts = 0

    async def flaky(_body: Any, _ctx: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("rate_limit: temporary failure")
        return {"ok": True, "attempts": attempts}

    policy = RetryPolicy(max_attempts=3, initial_delay_ms=1, jitter=False)

    @agent_endpoint(path="/flaky", runnable=_FakeRunnable(flaky), retry=policy)
    async def flaky_ep(body: dict, ctx: Any = None) -> dict:
        return {}

    recorder = _RetryRecorder()
    app = App(hooks=[recorder])

    with TestClient(app.fastapi) as client:
        resp = client.post("/flaky", json={})

    assert resp.status_code == 200
    assert resp.json() == {"result": {"ok": True, "attempts": 3}}
    assert attempts == 3
    assert len(recorder.events) == 2
    assert [e[0] for e in recorder.events] == [1, 2]


def test_retry_exhausted_returns_502():
    async def always_fail(_body: Any, _ctx: Any) -> dict[str, Any]:
        raise RuntimeError("server_error: 503 unavailable")

    policy = RetryPolicy(max_attempts=2, initial_delay_ms=1, jitter=False)

    @agent_endpoint(path="/exhausted", runnable=_FakeRunnable(always_fail), retry=policy)
    async def exhausted_ep(body: dict, ctx: Any = None) -> dict:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        resp = client.post("/exhausted", json={})

    assert resp.status_code == 502
    assert resp.json()["type"] == "retry_exhausted"


def test_timeout_returns_504():
    async def slow(_body: Any, _ctx: Any) -> dict[str, Any]:
        await asyncio.sleep(0.5)
        return {"ok": True}

    @agent_endpoint(
        path="/slow",
        runnable=_FakeRunnable(slow),
        timeout=Timeout(total_ms=30),
    )
    async def slow_ep(body: dict, ctx: Any = None) -> dict:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        resp = client.post("/slow", json={})

    assert resp.status_code == 504
    assert resp.json()["type"] == "timeout_exceeded"


def test_circuit_breaker_opens_and_returns_503():
    calls = 0

    async def failing(_body: Any, _ctx: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise RuntimeError("downstream error")

    breaker = CircuitBreaker(failure_threshold=2, reset_timeout_ms=60000)

    @agent_endpoint(
        path="/external",
        runnable=_FakeRunnable(failing),
        circuit_breaker=breaker,
    )
    async def external_ep(body: dict, ctx: Any = None) -> dict:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        r1 = client.post("/external", json={})
        r2 = client.post("/external", json={})
        assert breaker.state == CircuitState.OPEN
        r3 = client.post("/external", json={})

    assert r1.status_code == 500
    assert r2.status_code == 500
    assert r3.status_code == 503
    assert r3.json()["type"] == "circuit_open"
    assert calls == 2


def test_streaming_endpoint_does_not_retry_and_applies_timeout():
    stream_calls = 0

    class _FlakyStreamRunnable:
        async def stream(self, _body: Any, _ctx: Any) -> AsyncIterator[StreamEvent]:
            nonlocal stream_calls
            stream_calls += 1
            yield StreamEvent(type=StreamEventType.TOKEN, data={"content": "hi"})
            await asyncio.sleep(0.5)
            yield StreamEvent(type=StreamEventType.DONE, data={})

    @agent_endpoint(
        path="/stream-timeout",
        runnable=_FlakyStreamRunnable(),
        stream=True,
        retry=RetryPolicy(max_attempts=3, initial_delay_ms=1, jitter=False),
        timeout=Timeout(total_ms=30),
    )
    async def stream_ep(body: dict, ctx: Any = None) -> dict:
        return {}

    app = App()
    with TestClient(app.fastapi) as client:
        resp = client.post("/stream-timeout", json={})

    assert resp.status_code == 200
    assert "event: token" in resp.text
    assert "event: error" in resp.text
    assert "timed out" in resp.text.lower()
    assert stream_calls == 1
