"""Tests for reliability options on agent_endpoint."""

import asyncio

from fastapi.testclient import TestClient
from pydantic import BaseModel

from fastagentic import App, agent_endpoint
from fastagentic.decorators import reset_registries
from fastagentic.reliability import CircuitBreaker, RetryPolicy, Timeout


class Payload(BaseModel):
    value: int


class FakeAdapter:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def invoke(self, body, ctx):
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else self.outcomes[0] if self.outcomes else None
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return await outcome(body)
        return outcome


def test_retry_retries_failing_runnable_then_succeeds():
    reset_registries()
    adapter = FakeAdapter([Exception("rate_limit error"), Exception("rate_limit error"), {"ok": True}])
    retry = RetryPolicy(max_attempts=3, initial_delay_ms=1, jitter=False, retry_on=["rate_limit"])

    @agent_endpoint(path="/retry", runnable=adapter, input_model=Payload, retry=retry)
    async def handler(body: Payload) -> dict:
        return {"unused": True}

    app = App(title="Reliability Test")
    with TestClient(app.fastapi) as client:
        response = client.post("/retry", json={"value": 1})

    assert response.status_code == 200
    assert response.json() == {"result": {"ok": True}}
    assert adapter.calls == 3


def test_timeout_returns_504():
    reset_registries()
    timeout = Timeout(total_ms=50)

    async def slow(body):
        await asyncio.sleep(0.5)
        return {"ok": True}

    adapter = FakeAdapter([slow])

    @agent_endpoint(path="/timeout", runnable=adapter, input_model=Payload, timeout=timeout)
    async def handler(body: Payload) -> dict:
        return {"unused": True}

    app = App(title="Reliability Test")
    with TestClient(app.fastapi) as client:
        response = client.post("/timeout", json={"value": 1})

    assert response.status_code == 504


def test_circuit_breaker_opens_returns_503():
    reset_registries()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_ms=60000)
    adapter = FakeAdapter([ValueError("boom")])

    @agent_endpoint(
        path="/breaker", runnable=adapter, input_model=Payload, circuit_breaker=breaker
    )
    async def handler(body: Payload) -> dict:
        return {"unused": True}

    app = App(title="Reliability Test")
    with TestClient(app.fastapi) as client:
        first = client.post("/breaker", json={"value": 1})
        assert first.status_code == 500
        second = client.post("/breaker", json={"value": 1})
        assert second.status_code == 503
