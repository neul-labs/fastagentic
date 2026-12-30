from types import SimpleNamespace

from fastagentic import App
from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


class FakeGraph:
    async def astream(self, input, config=None, stream_mode=None):
        yield {"a": {"x": 1}}
        yield {"b": None}
        yield {"__interrupt__": (SimpleNamespace(value="approve?", id="i1"),)}


async def test_updates_stream_handles_none_and_interrupt():
    adapter = LangGraphAdapter(FakeGraph(), stream_mode="updates", checkpoint_nodes=["a", "b"])
    ctx = AgentContext(run=RunContext(run_id="r1", endpoint="/x"), app=App(title="t"))

    events = [e async for e in adapter.stream({}, ctx)]

    assert not [e for e in events if e.type == StreamEventType.ERROR]

    messages = [e for e in events if e.type == StreamEventType.MESSAGE]
    assert len(messages) == 1
    assert messages[0].data["interrupt"] == [{"value": "approve?", "id": "i1"}]

    starts = [e.data["name"] for e in events if e.type == StreamEventType.NODE_START]
    ends = [e.data["name"] for e in events if e.type == StreamEventType.NODE_END]
    assert starts == ["a", "b"]
    assert ends == ["a", "b"]

    checkpoints = [e.data["node"] for e in events if e.type == StreamEventType.CHECKPOINT]
    assert checkpoints == ["a"]

    assert events[-1].type == StreamEventType.DONE
    assert events[-1].data["result"] == {"x": 1}
