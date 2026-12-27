"""Reproduce missing LangGraphAdapter checkpoints in issue #30."""

from collections.abc import AsyncIterator
from typing import Any

from fastagentic import App
from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


class FakeGraph:
    """A one-node graph whose node updates the whole state."""

    async def ainvoke(self, input: dict[str, int], **kwargs: Any) -> dict[str, int]:
        return {"count": input["count"] + 1}

    async def astream(
        self, input: dict[str, int], *, stream_mode: str | list[str], **kwargs: Any
    ) -> AsyncIterator[Any]:
        state = await self.ainvoke(input)
        updates = {"increment": state}
        if stream_mode == "values":
            yield state
        elif stream_mode == "updates":
            yield updates
        elif stream_mode == ["updates", "values"] or stream_mode == ["values", "updates"]:
            yield "updates", updates
            yield "values", state
        else:
            raise AssertionError(f"Unexpected stream mode: {stream_mode!r}")


def make_context() -> AgentContext:
    return AgentContext(run=RunContext(run_id="checkpoint-test", endpoint="/x"), app=App())


async def test_default_stream_records_checkpoint() -> None:
    ctx = make_context()
    adapter = LangGraphAdapter(FakeGraph(), checkpoint_nodes=[])
    events = [event async for event in adapter.stream({"count": 0}, ctx)]

    assert events[-1].type == StreamEventType.DONE
    assert events[-1].data["result"] == {"count": 1}
    assert ctx.run.checkpoints
    assert ctx.run.checkpoints[-1]["state"] == {"count": 1}


async def test_invoke_records_final_checkpoint() -> None:
    ctx = make_context()
    adapter = LangGraphAdapter(FakeGraph())

    assert await adapter.invoke({"count": 0}, ctx) == {"count": 1}
    assert ctx.run.checkpoints
    assert ctx.run.checkpoints[-1]["state"] == {"count": 1}


async def test_updates_mode_checkpoint_control() -> None:
    ctx = make_context()
    adapter = LangGraphAdapter(FakeGraph(), stream_mode="updates")
    events = [event async for event in adapter.stream({"count": 0}, ctx)]

    assert events[-1].type == StreamEventType.DONE
    assert ctx.run.checkpoints == [{"node": "increment", "state": {"count": 1}}]


async def test_default_stream_checkpoints_every_state_event() -> None:
    class TwoStepGraph(FakeGraph):
        async def astream(self, input, *, stream_mode, **kwargs):
            assert stream_mode == "values"
            yield {"count": input["count"]}
            yield {"count": input["count"] + 1}
            yield {"count": input["count"] + 2}

    ctx = make_context()
    events = [event async for event in LangGraphAdapter(TwoStepGraph()).stream({"count": 0}, ctx)]
    assert [entry["state"] for entry in ctx.run.checkpoints] == [
        {"count": 0},
        {"count": 1},
        {"count": 2},
    ]
    assert sum(event.type == StreamEventType.CHECKPOINT for event in events) == 3
    assert events[-1].data["result"] == {"count": 2}
