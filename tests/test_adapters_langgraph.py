"""Exercise LangGraphAdapter without installing LangGraph or calling a model."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from fastagentic import App
from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


class FakeGraph:
    """Record the adapter's arguments and replay the supplied graph output."""

    def __init__(self, *chunks: dict[str, Any], error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error

    async def ainvoke(self, input: Any, config: dict[str, Any]) -> dict[str, str]:
        self.input, self.config = input, config
        return {"answer": "ok"}

    async def astream(
        self, input: Any, config: dict[str, Any], stream_mode: str
    ) -> AsyncIterator[dict[str, Any]]:
        self.input, self.config, self.stream_mode = input, config, stream_mode
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def astream_events(
        self, input: Any, config: dict[str, Any], version: str
    ) -> AsyncIterator[dict[str, Any]]:
        self.input, self.config, self.version = input, config, version
        for chunk in self.chunks:
            yield chunk


@pytest.fixture
def ctx() -> AgentContext:
    return AgentContext(run=RunContext(run_id="run-123", endpoint="/graph"), app=App())


async def test_invoke_dumps_pydantic_input_and_sets_thread_id(ctx: AgentContext) -> None:
    class Question(BaseModel):
        text: str

    graph = FakeGraph()
    result = await LangGraphAdapter(graph).invoke(Question(text="hello"), ctx)

    assert graph.input == {"text": "hello"}
    assert graph.config["configurable"]["thread_id"] == ctx.run_id
    assert result == {"answer": "ok"}


async def test_values_stream_finishes_with_the_last_state(ctx: AgentContext) -> None:
    graph = FakeGraph({"step": 1}, {"step": 2})
    adapter = LangGraphAdapter(graph)

    events = [event async for event in adapter.stream({"step": 0}, ctx)]

    assert graph.stream_mode == "values"
    assert graph.input == {"step": 0}
    assert all(event.run_id == ctx.run_id for event in events)
    assert [(event.type, event.data) for event in events] == [
        (StreamEventType.TOKEN, {"state": {"step": 1}}),
        (StreamEventType.TOKEN, {"state": {"step": 2}}),
        (StreamEventType.DONE, {"result": {"step": 2}}),
    ]


async def test_updates_only_checkpoint_selected_nodes(ctx: AgentContext) -> None:
    graph = FakeGraph({"a": {"x": 1}}, {"b": {"y": 2}})
    adapter = LangGraphAdapter(graph, stream_mode="updates", checkpoint_nodes=["b"])

    events = [event async for event in adapter.stream({}, ctx)]

    assert graph.stream_mode == "updates"
    assert [(event.type, event.data) for event in events] == [
        (StreamEventType.NODE_START, {"name": "a"}),
        (StreamEventType.TOKEN, {"node": "a", "updates": {"x": 1}}),
        (StreamEventType.NODE_END, {"name": "a"}),
        (StreamEventType.NODE_START, {"name": "b"}),
        (StreamEventType.TOKEN, {"node": "b", "updates": {"y": 2}}),
        (StreamEventType.CHECKPOINT, {"node": "b"}),
        (StreamEventType.NODE_END, {"name": "b"}),
        (StreamEventType.DONE, {"result": {"x": 1, "y": 2}}),
    ]
    assert [cp["node"] for cp in ctx.run.checkpoints] == ["b"]


async def test_updates_checkpoint_all_nodes_by_default(ctx: AgentContext) -> None:
    graph = FakeGraph({"a": {"x": 1}}, {"b": {"y": 2}})
    adapter = LangGraphAdapter(graph, stream_mode="updates")

    events = [event async for event in adapter.stream({}, ctx)]

    assert [e.data["node"] for e in events if e.type == StreamEventType.CHECKPOINT] == ["a", "b"]
    assert [cp["node"] for cp in ctx.run.checkpoints] == ["a", "b"]


async def test_stream_error_identifies_current_node_and_ends_stream(ctx: AgentContext) -> None:
    graph = FakeGraph({"a": {"x": 1}}, {"b": {"y": 2}}, error=RuntimeError("lost connection"))
    adapter = LangGraphAdapter(graph, stream_mode="updates")

    events = [event async for event in adapter.stream({}, ctx)]

    types = [event.type for event in events]
    assert types.count(StreamEventType.ERROR) == 1
    assert StreamEventType.DONE not in types
    assert types[-1] == StreamEventType.ERROR
    assert events[-1].data == {"node": "b", "error": "lost connection"}


async def test_debug_stream_forwards_diagnostics(ctx: AgentContext) -> None:
    diagnostic = {"type": "task", "step": 1}
    graph = FakeGraph(diagnostic)
    adapter = LangGraphAdapter(graph, stream_mode="debug")

    events = [event async for event in adapter.stream({}, ctx)]

    assert graph.stream_mode == "debug"
    assert [e.type for e in events] == [StreamEventType.TOKEN, StreamEventType.DONE]
    assert events[0].data == {"debug": diagnostic}


async def test_stream_events_uses_v2_and_forwards_chat_tokens(ctx: AgentContext) -> None:
    graph = FakeGraph(
        {"event": "on_chat_model_stream", "data": {"chunk": SimpleNamespace(content="hi")}},
    )
    adapter = LangGraphAdapter(graph)

    events = [event async for event in adapter.stream_events({}, ctx)]

    assert graph.version == "v2"
    assert graph.config["configurable"]["thread_id"] == ctx.run_id
    assert [e.type for e in events] == [StreamEventType.TOKEN, StreamEventType.DONE]
    assert events[0].data == {"content": "hi"}


def test_builders_preserve_other_settings_without_mutating_original() -> None:
    graph = FakeGraph()
    original = LangGraphAdapter(graph, stream_mode="updates", checkpoint_nodes=["a"])

    selected = original.with_checkpoints(["b"])
    debug = original.with_stream_mode("debug")

    assert selected is not original and debug is not original
    assert selected.graph is debug.graph is graph
    assert (selected.checkpoint_nodes, selected.stream_mode) == (["b"], "updates")
    assert (debug.checkpoint_nodes, debug.stream_mode) == (["a"], "debug")
    assert (original.checkpoint_nodes, original.stream_mode) == (["a"], "updates")
