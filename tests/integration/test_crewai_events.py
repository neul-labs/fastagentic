"""Exercise the installed CrewAI bus without a model or network access."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from fastagentic.adapters.base import AdapterContext
from fastagentic.adapters.crewai import CrewAIAdapter, StreamEventType


@pytest.mark.asyncio
async def test_stream_crewai_events():
    events = pytest.importorskip("crewai.events")
    bus = events.crewai_event_bus

    def kickoff(inputs):
        now = datetime.now(timezone.utc)
        tool = {"tool_name": "lookup", "tool_args": {"key": "example"}}
        for event in (
            events.LLMStreamChunkEvent(call_id="call", chunk="hello"),
            events.ToolUsageStartedEvent(**tool),
            events.ToolUsageFinishedEvent(**tool, started_at=now, finished_at=now, output="found"),
        ):
            future = bus.emit(crew, event)
            if future is not None:
                future.result(timeout=5)
        return "done"

    crew = SimpleNamespace(agents=[], tasks=[], kickoff=kickoff)
    adapter = CrewAIAdapter(crew, checkpoint_tasks=False)
    ctx = AdapterContext(
        agent_ctx=SimpleNamespace(run_id="example", run=SimpleNamespace(checkpoints=[]))
    )
    result = [event async for event in adapter.stream({}, ctx)]
    assert [event.type for event in result] == [
        StreamEventType.NODE_START,
        StreamEventType.TOKEN,
        StreamEventType.TOOL_CALL,
        StreamEventType.TOOL_RESULT,
        StreamEventType.NODE_END,
        StreamEventType.DONE,
    ]
    assert result[1].data == {"content": "hello"}
    assert result[2].data == {"name": "lookup", "input": {"key": "example"}}
    assert result[3].data == {"name": "lookup", "output": "found"}
