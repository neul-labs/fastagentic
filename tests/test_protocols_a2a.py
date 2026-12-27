"""Tests for A2A protocol."""

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, field_validator

from fastagentic import App, decorators
from fastagentic.context import UserInfo
from fastagentic.decorators import agent_endpoint
from fastagentic.hooks.base import Hook, HookContext, HookResult
from fastagentic.protocols import a2a
from fastagentic.protocols.a2a import (
    A2A_VERSION,
    A2ATask,
    InMemoryTaskStore,
    TaskStatus,
    configure_a2a,
)


class TestA2ATaskStatus:
    """Tests for TaskStatus enum."""

    def test_task_status_values(self):
        """Test TaskStatus enum values."""
        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.RUNNING.value == "running"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"
        assert TaskStatus.CANCELLED.value == "cancelled"


class TestA2ATask:
    """Tests for A2ATask dataclass."""

    def test_create_task(self):
        """Test creating an A2A task."""
        task = A2ATask(task_id="test-123", skill="test_skill", input={"message": "hello"})
        assert task.task_id == "test-123"
        assert task.skill == "test_skill"
        assert task.input["message"] == "hello"
        assert task.status == TaskStatus.PENDING
        assert task.result is None
        assert task.error is None
        assert task.cancelled is False

    def test_task_with_custom_status(self):
        """Test task with custom initial status."""
        task = A2ATask(task_id="test-456", skill="skill2", input={}, status=TaskStatus.RUNNING)
        assert task.status == TaskStatus.RUNNING

    def test_task_with_result(self):
        """Test task with result."""
        task = A2ATask(
            task_id="test-789",
            skill="skill3",
            input={},
            status=TaskStatus.COMPLETED,
            result={"output": "success"},
        )
        assert task.result == {"output": "success"}


class TestInMemoryTaskStore:
    """Tests for InMemoryTaskStore."""

    @pytest.fixture
    def store(self):
        """Create a fresh task store."""
        return InMemoryTaskStore()

    @pytest.mark.asyncio
    async def test_create_task(self, store):
        """Test creating a task."""
        task = A2ATask(task_id="create-1", skill="test_skill", input={"key": "value"})
        await store.create(task)

        retrieved = await store.get("create-1")
        assert retrieved is not None
        assert retrieved.task_id == "create-1"

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, store):
        """Test getting non-existent task."""
        result = await store.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_update_task(self, store):
        """Test updating a task."""
        task = A2ATask(task_id="update-1", skill="test", input={})
        await store.create(task)

        task.status = TaskStatus.RUNNING
        task.result = {"updated": True}
        await store.update(task)

        retrieved = await store.get("update-1")
        assert retrieved.status == TaskStatus.RUNNING
        assert retrieved.result == {"updated": True}

    @pytest.mark.asyncio
    async def test_cancel_pending_task(self, store):
        """Test cancelling a pending task."""
        task = A2ATask(task_id="cancel-1", skill="test", input={})
        await store.create(task)

        result = await store.cancel("cancel-1")
        assert result is True

        retrieved = await store.get("cancel-1")
        assert retrieved.status == TaskStatus.CANCELLED
        assert retrieved.cancelled is True

    @pytest.mark.asyncio
    async def test_cancel_completed_task_fails(self, store):
        """Test cancelling a completed task fails."""
        task = A2ATask(
            task_id="cancel-2",
            skill="test",
            input={},
            status=TaskStatus.COMPLETED,
            result={"done": True},
        )
        await store.create(task)

        result = await store.cancel("cancel-2")
        assert result is False

        retrieved = await store.get("cancel-2")
        assert retrieved.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_list_by_skill(self, store):
        """Test listing tasks by skill."""
        await store.create(A2ATask(task_id="1", skill="skill_a", input={}))
        await store.create(A2ATask(task_id="2", skill="skill_b", input={}))
        await store.create(A2ATask(task_id="3", skill="skill_a", input={}))

        skill_a_tasks = await store.list_by_skill("skill_a")
        assert len(skill_a_tasks) == 2

        skill_b_tasks = await store.list_by_skill("skill_b")
        assert len(skill_b_tasks) == 1

    @pytest.mark.asyncio
    async def test_delete_task(self, store):
        """Test deleting a task."""
        task = A2ATask(task_id="delete-1", skill="test", input={})
        await store.create(task)

        result = await store.delete("delete-1")
        assert result is True

        retrieved = await store.get("delete-1")
        assert retrieved is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, store):
        """Test deleting non-existent task returns False."""
        result = await store.delete("nonexistent")
        assert result is False


class TestA2APingEndpoint:
    """Tests for A2A ping endpoint."""

    def test_ping_returns_ok(self):
        """Test ping endpoint returns OK."""
        app = App(title="Test Agent")
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.get("/a2a/ping")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["version"] == A2A_VERSION
        assert data["agent"] == "Test Agent"

    def test_ping_when_disabled(self):
        """Test ping returns 404 when A2A is disabled."""
        app = App(title="Test Agent")
        configure_a2a(app, enabled=False)

        client = TestClient(app.fastapi)
        response = client.get("/a2a/ping")
        assert response.status_code == 404


class TestA2AAgentsEndpoint:
    """Tests for A2A agents listing endpoint."""

    def test_list_agents(self):
        """Test listing agents."""
        app = App(
            title="My Agent",
            version="1.0.0",
        )
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.get("/a2a/agents")

        assert response.status_code == 200
        data = response.json()
        agents = data["agents"]
        assert len(agents) == 1
        assert agents[0]["name"] == "My Agent"
        assert agents[0]["version"] == "1.0.0"
        assert "a2a/v" in agents[0]["protocols"][0]

    def test_registry_uses_request_base_url(self):
        app = App(title="Discovery")
        configure_a2a(app)
        client = TestClient(app.fastapi, base_url="https://agents.test:8443")

        response = client.get("/a2a/agents")

        assert response.status_code == 200
        assert response.json()["agents"][0]["url"] == "https://agents.test:8443"

    def test_registry_prefers_public_url(self):
        app = App(title="Discovery")
        configure_a2a(app, public_url="https://public.test/agents/")
        client = TestClient(app.fastapi, base_url="http://internal.test")

        response = client.get("/a2a/agents")

        assert response.status_code == 200
        assert response.json()["agents"][0]["url"] == "https://public.test/agents"


class TestA2ATasksEndpoints:
    """Tests for A2A task endpoints."""

    def test_get_nonexistent_task(self):
        """Test getting a non-existent task returns 404."""
        app = App(title="Test Agent")
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.get("/a2a/tasks/nonexistent-id")

        assert response.status_code == 404

    def test_cancel_nonexistent_task(self):
        """Test cancelling non-existent task returns 404."""
        app = App(title="Test Agent")
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.delete("/a2a/tasks/nonexistent-id")

        assert response.status_code == 404

    def test_create_task_missing_skill(self):
        """Test creating task without skill returns 400."""
        app = App(title="Test Agent")
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.post("/a2a/tasks", json={"input": {"message": "hello"}})

        assert response.status_code == 400
        assert "skill" in response.json()["error"].lower()


class TestA2AWithEndpoints:
    """Tests for A2A with registered agent endpoints."""

    def test_create_task_with_skill(self):
        """Test creating task with registered skill."""

        @agent_endpoint(path="/test-endpoint", name="test_endpoint", a2a_skill="my_test_skill")
        async def my_handler(input: dict) -> dict:
            return {"result": "handled"}

        app = App(title="Test Agent")
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.post(
            "/a2a/tasks", json={"skill": "my_test_skill", "input": {"message": "test"}}
        )

        assert response.status_code == 200
        data = response.json()
        assert "task_id" in data
        assert data["skill"] == "my_test_skill"
        assert data["status"] == "pending"

    def test_create_task_skill_not_found(self):
        """Test creating task with unknown skill returns 404."""

        @agent_endpoint(path="/handler", name="test_endpoint", a2a_skill="known_skill")
        async def handler(input: dict) -> dict:
            return {}

        app = App(title="Test Agent")
        configure_a2a(app)

        client = TestClient(app.fastapi)
        response = client.post("/a2a/tasks", json={"skill": "unknown_skill", "input": {}})

        assert response.status_code == 404
        data = response.json()
        assert "not found" in data["error"].lower()


class _TicketIn(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class _TicketOut(BaseModel):
    summary: str
    user_id: str | None = None


class _FakeAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    async def invoke(self, payload: Any, ctx: Any) -> dict[str, Any]:
        self.calls.append((payload, ctx))
        return {
            "summary": f"adapter:{payload.text}",
            "user_id": ctx.user.id if ctx.user else None,
            "_secret": "do-not-expose",
        }


class _RecordingHook(Hook):
    def __init__(self, *, reject_request: bool = False) -> None:
        self.events: list[str] = []
        self.reject_request = reject_request

    async def on_request(self, ctx: HookContext) -> HookResult:
        self.events.append("on_request")
        if self.reject_request:
            return HookResult.reject("blocked by policy")
        return HookResult.proceed()

    async def on_response(self, ctx: HookContext) -> HookResult:
        self.events.append("on_response")
        return HookResult.proceed()

    async def on_error(self, ctx: HookContext) -> HookResult:
        self.events.append("on_error")
        return HookResult.proceed()


class TestA2AEndpointExecution:
    """Tests for running endpoints with runnables, input models, and hooks via A2A."""

    @pytest.mark.asyncio
    async def test_a2a_task_runs_adapter_and_input_model(self, monkeypatch):
        """An endpoint with runnable= and input_model= runs through POST /a2a/tasks."""
        store = InMemoryTaskStore()
        monkeypatch.setattr(a2a, "_task_store", store)
        monkeypatch.setattr(decorators, "_endpoints", {})
        adapter = _FakeAdapter()
        hook = _RecordingHook()

        @agent_endpoint(
            path="/triage",
            runnable=adapter,
            input_model=_TicketIn,
            output_model=_TicketOut,
            a2a_skill="triage",
        )
        async def triage(ticket: _TicketIn) -> _TicketOut:
            raise AssertionError("direct handler should not run when runnable is set")

        app = App(title="Triage Agent", hooks=[hook])
        configure_a2a(app)

        async with AsyncClient(
            transport=ASGITransport(app=app.fastapi), base_url="http://test"
        ) as client:
            create_resp = await client.post(
                "/a2a/tasks",
                json={"skill": "triage", "input": {"text": "login broken"}},
                headers={"Authorization": "Bearer secret-token"},
            )
            assert create_resp.status_code == 200
            task_id = create_resp.json()["task_id"]

            status_data = {}
            for _ in range(50):
                status_resp = await client.get(f"/a2a/tasks/{task_id}")
                assert status_resp.status_code == 200
                status_data = status_resp.json()
                if status_data["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.01)

        assert status_data["status"] == "completed"
        assert status_data["result"]["summary"] == "adapter:login broken"
        assert status_data["result"]["user_id"] is not None
        assert "_secret" not in status_data["result"]
        assert len(adapter.calls) == 1
        received_payload, received_ctx = adapter.calls[0]
        assert isinstance(received_payload, _TicketIn)
        assert received_ctx.run.endpoint == "/triage"
        assert isinstance(received_ctx.user, UserInfo)
        assert hook.events == ["on_request", "on_response"]

    @pytest.mark.asyncio
    async def test_a2a_task_runs_single_model_handler_without_ctx(self, monkeypatch):
        """An endpoint taking one input_model argument without ctx succeeds via A2A."""
        store = InMemoryTaskStore()
        monkeypatch.setattr(a2a, "_task_store", store)
        monkeypatch.setattr(decorators, "_endpoints", {})

        @agent_endpoint(
            path="/summarize",
            input_model=_TicketIn,
            output_model=_TicketOut,
            a2a_skill="summarize",
        )
        async def summarize(ticket: _TicketIn) -> _TicketOut:
            return _TicketOut(summary=ticket.text.upper())

        app = App(title="Summary Agent")
        configure_a2a(app)

        async with AsyncClient(
            transport=ASGITransport(app=app.fastapi), base_url="http://test"
        ) as client:
            create_resp = await client.post(
                "/a2a/tasks",
                json={"skill": "summarize", "input": {"text": "hello"}},
            )
            assert create_resp.status_code == 200
            task_id = create_resp.json()["task_id"]

            status_data = {}
            for _ in range(50):
                status_resp = await client.get(f"/a2a/tasks/{task_id}")
                status_data = status_resp.json()
                if status_data["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.01)

        assert status_data["status"] == "completed"
        assert status_data["result"] == {"summary": "HELLO", "user_id": None}

    @pytest.mark.asyncio
    async def test_a2a_task_invalid_input_returns_400(self, monkeypatch):
        """Invalid input against input_model returns 400 and does not enqueue a task."""
        store = InMemoryTaskStore()
        monkeypatch.setattr(a2a, "_task_store", store)
        monkeypatch.setattr(decorators, "_endpoints", {})

        @agent_endpoint(
            path="/validated",
            input_model=_TicketIn,
            a2a_skill="validated",
        )
        async def validated(ticket: _TicketIn) -> dict:
            return {"ok": True}

        app = App(title="Validation Agent")
        configure_a2a(app)

        async with AsyncClient(
            transport=ASGITransport(app=app.fastapi), base_url="http://test"
        ) as client:
            missing_field = await client.post(
                "/a2a/tasks",
                json={"skill": "validated", "input": {}},
            )
            blank_field = await client.post(
                "/a2a/tasks",
                json={"skill": "validated", "input": {"text": "   "}},
            )

        assert missing_field.status_code == 400
        assert "details" in missing_field.json()
        assert blank_field.status_code == 400
        assert await store.list_by_skill("validated") == []

    @pytest.mark.asyncio
    async def test_a2a_task_hook_rejection_fails_task(self, monkeypatch):
        """A rejecting on_request hook stops execution and marks the A2A task failed."""
        store = InMemoryTaskStore()
        monkeypatch.setattr(a2a, "_task_store", store)
        monkeypatch.setattr(decorators, "_endpoints", {})
        ran = False

        @agent_endpoint(
            path="/guarded",
            input_model=_TicketIn,
            a2a_skill="guarded",
        )
        async def guarded(ticket: _TicketIn) -> dict:
            nonlocal ran
            ran = True
            return {"ok": True}

        app = App(title="Guarded Agent", hooks=[_RecordingHook(reject_request=True)])
        configure_a2a(app)

        async with AsyncClient(
            transport=ASGITransport(app=app.fastapi), base_url="http://test"
        ) as client:
            create_resp = await client.post(
                "/a2a/tasks",
                json={"skill": "guarded", "input": {"text": "hello"}},
            )
            assert create_resp.status_code == 200
            task_id = create_resp.json()["task_id"]

            status_data = {}
            for _ in range(50):
                status_resp = await client.get(f"/a2a/tasks/{task_id}")
                status_data = status_resp.json()
                if status_data["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.01)

        assert ran is False
        assert status_data["status"] == "failed"
        assert "blocked by policy" in status_data["error"]


class TestA2AProtocolVersion:
    """Tests for A2A protocol version."""

    def test_version_format(self):
        """Test version follows expected format."""
        # Version should be something like "0.3"
        assert "." in A2A_VERSION
        parts = A2A_VERSION.split(".")
        assert len(parts) == 2
        assert all(p.isdigit() for p in parts)
