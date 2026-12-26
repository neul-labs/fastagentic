"""Offline tests for LangGraph v2 event conversion."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.types import StreamEventType


@pytest.mark.parametrize("event_type", ["on_chain_start", "on_chain_end"])
@pytest.mark.parametrize(
    "chain",
    [
        {"name": "LangGraph"},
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
