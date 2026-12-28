"""Offline tests for LangGraph v2 event conversion."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

from fastagentic import App
from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


@pytest.mark.parametrize("event_type", ["on_chain_start", "on_chain_end"])
@pytest.mark.parametrize(
    "chain",
    [
        {"name": "LangGraph"},
        {"name": "__start__", "metadata": {"langgraph_node": "__start__"}},
        {"name": "__end__", "metadata": {"langgraph_node": "__end__"}},
        {"name": "RunnableSequence", "metadata": {"langgraph_node": "research"}},
    ],
)
def test_ignore_graph_and_nested_chains(event_type: str, chain: dict[str, Any]) -> None:
    event = {"event": event_type, **chain}
    assert LangGraphAdapter(Mock())._convert_event(event, "run") is None


def test_node_boundaries_preserve_name_and_output() -> None:
    adapter = LangGraphAdapter(Mock())
    node = {"name": "research", "metadata": {"langgraph_node": "research"}}
    start = adapter._convert_event({**node, "event": "on_chain_start"}, "run")
    end = adapter._convert_event(
        {**node, "event": "on_chain_end", "data": {"output": {"answer": 42}}}, "run"
    )

    assert start is not None and start.type == StreamEventType.NODE_START
    assert start.data == {"name": "research"}
    assert end is not None and end.type == StreamEventType.NODE_END
    assert end.data == {"name": "research", "output": {"answer": 42}}


@pytest.mark.parametrize(
    ("event_type", "data", "expected_type", "payload"),
    [
        (
            "on_chat_model_stream",
            {"chunk": SimpleNamespace(content="hi")},
            StreamEventType.TOKEN,
            {"content": "hi"},
        ),
        (
            "on_tool_start",
            {"input": {"query": "hi"}},
            StreamEventType.TOOL_CALL,
            {"name": "search", "input": {"query": "hi"}},
        ),
        (
            "on_tool_end",
            {"output": "hello"},
            StreamEventType.TOOL_RESULT,
            {"name": "search", "output": "hello"},
        ),
    ],
)
@pytest.mark.parametrize("node", ["research", None])
def test_token_and_tool_events_include_source_node(
    event_type: str,
    data: dict[str, Any],
    expected_type: StreamEventType,
    payload: dict[str, Any],
    node: str | None,
) -> None:
    event = {"event": event_type, "name": "search", "data": data}
    if node is not None:
        event["metadata"] = {"langgraph_node": node}

    result = LangGraphAdapter(Mock())._convert_event(event, "run")

    assert result is not None and result.type == expected_type
    assert result.run_id == "run"
    assert result.data == {**payload, "node": node}


@pytest.mark.parametrize(
    ("parents", "namespace", "expected_outputs"),
    [
        (["graph", "outer", "sequence"], "research:1", ["outer"]),
        (["graph", "outer", "subgraph"], "research:1|research:2", ["inner", "outer"]),
        (["graph"], "research:2", ["inner", "outer"]),
    ],
    ids=["nested runnable", "subgraph", "parallel node"],
)
async def test_same_name_chains(
    parents: list[str], namespace: str, expected_outputs: list[str]
) -> None:
    outer = {
        "name": "research",
        "run_id": "outer",
        "parent_ids": ["graph"],
        "metadata": {"langgraph_node": "research", "langgraph_checkpoint_ns": "research:1"},
    }
    inner = {
        "name": "research",
        "run_id": "inner",
        "parent_ids": parents,
        "metadata": {"langgraph_node": "research", "langgraph_checkpoint_ns": namespace},
    }
    graph = MagicMock()
    graph.astream_events.return_value.__aiter__.return_value = [
        {**outer, "event": "on_chain_start"},
        {**inner, "event": "on_chain_start"},
        {**inner, "event": "on_tool_start", "name": "search", "data": {"input": "query"}},
        {**inner, "event": "on_chain_end", "data": {"output": "inner"}},
        {**outer, "event": "on_chain_end", "data": {"output": "outer"}},
    ]
    ctx = AgentContext(run=RunContext(run_id="request", endpoint="/graph"), app=App())
    events = [e async for e in LangGraphAdapter(graph).stream_events({}, ctx)]

    assert all(e.run_id == "request" for e in events)
    assert [e.type for e in events].count(StreamEventType.NODE_START) == len(expected_outputs)
    outputs = [e.data["output"] for e in events if e.type == StreamEventType.NODE_END]
    assert outputs == expected_outputs
    assert [e.data["node"] for e in events if e.type == StreamEventType.TOOL_CALL] == ["research"]
    assert events[-1].type == StreamEventType.DONE
