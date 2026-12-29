"""Offline tests for LangGraphAdapter streaming and checkpoints."""

from __future__ import annotations

from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

import pytest

from fastagentic import App
from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


@dataclass
class _FakeMessageChunk:
    content: Any = ""
    tool_call_chunks: list[dict[str, Any]] = field(default_factory=list)


class _FakeGraph:
    def __init__(self, stream_items: list[Any]) -> None:
        self._stream_items = stream_items
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, input: Any, config: Any = None) -> dict[str, Any]:
        return {"output": input}

    async def astream(self, input: Any, config: Any = None, stream_mode: Any = "values"):
        self.calls.append({"input": input, "config": config, "stream_mode": stream_mode})
        for item in self._stream_items:
            yield item

    async def astream_events(self, input: Any, config: Any = None, version: str = "v2"):
        for item in self._stream_items:
            yield item


class _Ctx:
    def __init__(self) -> None:
        app = App(title="test")
        self.ctx = AgentContext(run=RunContext(run_id="r1", endpoint="/chat"), app=app)


@pytest.mark.asyncio
async def test_default_stream_checkpoints_each_full_state() -> None:
    states = [{"query": "hi"}, {"query": "hi", "answer": "hello"}]
    graph = _FakeGraph(states)
    ctx = _Ctx().ctx
    adapter = LangGraphAdapter(graph)

    events = [event async for event in adapter.stream(states[0], ctx)]

    assert graph.calls[0]["stream_mode"] == "values"
    assert len(ctx.run.checkpoints) > 0
    assert [cp["state"] for cp in ctx.run.checkpoints] == states
    assert [event.type for event in events] == [
        StreamEventType.TOKEN,
        StreamEventType.TOKEN,
        StreamEventType.DONE,
    ]
    assert events[-1].data == {"result": states[-1]}


@pytest.mark.asyncio
async def test_invoke_checkpoints_final_state_once() -> None:
    ctx = _Ctx().ctx
    adapter = LangGraphAdapter(_FakeGraph([]))

    result = await adapter.invoke({"query": "hi"}, ctx)

    assert result == {"output": {"query": "hi"}}
    assert len(ctx.run.checkpoints) > 0
    assert [cp["state"] for cp in ctx.run.checkpoints] == [result]


@pytest.mark.asyncio
async def test_invoke_resumes_from_an_interrupted_values_stream() -> None:
    ctx = _Ctx().ctx
    graph = _FakeGraph([{"step": 1}, {"step": 2}])
    adapter = LangGraphAdapter(graph, checkpoint_nodes=[])

    async with aclosing(adapter.stream({}, ctx)) as stream:
        first = await anext(stream)
        first.data["state"]["step"] = 99

    result = await adapter.invoke({"query": "continue"}, ctx)

    assert ctx.run.is_resumed
    assert result == {"output": {"query": "continue", "step": 1}}
    assert ctx.run.checkpoints[-1]["state"] == result


@pytest.mark.asyncio
async def test_non_dict_value_can_be_merged_on_resume() -> None:
    ctx = _Ctx().ctx
    adapter = LangGraphAdapter(_FakeGraph(["done"]))

    async for _ in adapter.stream({}, ctx):
        pass

    assert ctx.run.checkpoints == [{"state": {"output": "done"}}]
    assert await adapter.invoke({}, ctx) == {"output": {"output": "done"}}


@pytest.mark.asyncio
async def test_checkpoint_nodes_filters_only_updates_in_multi_mode() -> None:
    state = {"query": "hi", "answer": "hello"}
    graph = _FakeGraph(
        [
            ("updates", {"read": {"query": "hi"}}),
            ("updates", {"reply": {"answer": "hello"}}),
            ("values", state),
        ]
    )
    ctx = _Ctx().ctx
    adapter = LangGraphAdapter(graph, stream_mode=["updates", "values"], checkpoint_nodes=["reply"])

    events = [event async for event in adapter.stream({}, ctx)]

    assert ctx.run.checkpoints == [
        {"node": "reply", "state": {"answer": "hello"}},
        {"state": state},
    ]
    assert [e.data for e in events if e.type == StreamEventType.CHECKPOINT] == [{"node": "reply"}]


@pytest.mark.asyncio
async def test_messages_mode_streams_tokens_and_node_transitions():
    graph = _FakeGraph(
        [
            (_FakeMessageChunk(content="Hel"), {"langgraph_node": "chat"}),
            (_FakeMessageChunk(content="lo"), {"langgraph_node": "chat"}),
            (_FakeMessageChunk(content=" done"), {"langgraph_node": "summarize"}),
        ]
    )
    adapter = LangGraphAdapter(graph, stream_mode="messages")

    events = [event async for event in adapter.stream({"query": "hi"}, _Ctx().ctx)]

    assert [e.type for e in events] == [
        StreamEventType.NODE_START,
        StreamEventType.TOKEN,
        StreamEventType.TOKEN,
        StreamEventType.NODE_END,
        StreamEventType.NODE_START,
        StreamEventType.TOKEN,
        StreamEventType.NODE_END,
        StreamEventType.DONE,
    ]
    assert events[0].data == {"name": "chat"}
    assert events[1].data == {"content": "Hel", "node": "chat"}
    assert events[2].data == {"content": "lo", "node": "chat"}
    assert events[3].data == {"name": "chat"}
    assert events[4].data == {"name": "summarize"}
    assert events[5].data == {"content": " done", "node": "summarize"}
    assert events[6].data == {"name": "summarize"}
    assert events[7].data == {"result": {"content": "Hello done"}}


@pytest.mark.asyncio
async def test_messages_mode_handles_content_blocks_and_tool_call_chunks():
    graph = _FakeGraph(
        [
            (
                _FakeMessageChunk(
                    content=[
                        {"type": "text", "text": "Checking "},
                        {"type": "image", "url": "https://example.com/a.png"},
                        "weather",
                    ],
                    tool_call_chunks=[
                        {"name": "get_weather", "args": '{"city":"NYC"}', "id": "tc1"}
                    ],
                ),
                {"langgraph_node": "agent"},
            )
        ]
    )
    adapter = LangGraphAdapter(graph, stream_mode="messages")

    events = [event async for event in adapter.stream({}, _Ctx().ctx)]

    tokens = [e for e in events if e.type == StreamEventType.TOKEN]
    tool_calls = [e for e in events if e.type == StreamEventType.TOOL_CALL]

    assert len(tokens) == 1
    assert tokens[0].data == {"content": "Checking weather", "node": "agent"}
    assert len(tool_calls) == 1
    assert tool_calls[0].data == {
        "name": "get_weather",
        "args": '{"city":"NYC"}',
        "id": "tc1",
        "node": "agent",
    }


@pytest.mark.asyncio
async def test_multi_mode_messages_and_updates_emits_tokens_and_checkpoints():
    graph = _FakeGraph(
        [
            ("messages", (_FakeMessageChunk(content="Hi "), {"langgraph_node": "chat"})),
            ("messages", (_FakeMessageChunk(content="there"), {"langgraph_node": "chat"})),
            ("updates", {"chat": {"messages": ["Hi there"]}}),
        ]
    )
    adapter = LangGraphAdapter(
        graph,
        checkpoint_nodes=["chat"],
        stream_mode=["messages", "updates"],
    )

    events = [event async for event in adapter.stream({"query": "hello"}, _Ctx().ctx)]

    assert graph.calls[0]["stream_mode"] == ["messages", "updates"]
    token_events = [e for e in events if e.type == StreamEventType.TOKEN]
    checkpoint_events = [e for e in events if e.type == StreamEventType.CHECKPOINT]
    done_event = events[-1]

    assert token_events[0].data == {"content": "Hi ", "node": "chat"}
    assert token_events[1].data == {"content": "there", "node": "chat"}
    assert token_events[2].data == {"node": "chat", "updates": {"messages": ["Hi there"]}}
    assert len(checkpoint_events) == 1
    assert checkpoint_events[0].data == {"node": "chat"}
    assert done_event.type == StreamEventType.DONE
    assert done_event.data == {"result": {"messages": ["Hi there"]}}


def test_with_stream_mode_accepts_list_and_preserves_checkpoints():
    base = LangGraphAdapter(_FakeGraph([]), checkpoint_nodes=["a"], stream_mode="values")
    updated = base.with_stream_mode(["messages", "updates"])

    assert updated is not base
    assert updated.checkpoint_nodes == ["a"]
    assert updated.stream_mode == ["messages", "updates"]
    assert base.stream_mode == "values"
