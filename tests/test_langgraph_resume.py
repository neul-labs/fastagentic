from fastagentic import App
from fastagentic.adapters.langgraph import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


class FakeGraph:
    def __init__(self):
        self.inputs = []

    async def astream(self, input, config=None, stream_mode=None):
        self.inputs.append(input)
        yield {"a": {"x": "first", "y": 1}}
        yield {"b": {"x": "second", "y": 2}}


def make_ctx():
    return AgentContext(run=RunContext(run_id="r1", endpoint="/x"), app=App(title="t"))


async def test_checkpoint_ids_are_in_events_and_run():
    adapter = LangGraphAdapter(FakeGraph(), stream_mode="updates")
    ctx = make_ctx()

    events = [e async for e in adapter.stream({}, ctx)]

    event_ids = [e.data["checkpoint_id"] for e in events if e.type == StreamEventType.CHECKPOINT]
    assert event_ids == [cp["checkpoint_id"] for cp in ctx.run.checkpoints]
    assert len(set(event_ids)) == 2
    assert all(event_ids)


async def test_resume_from_uses_requested_checkpoint_and_new_input():
    graph = FakeGraph()
    adapter = LangGraphAdapter(graph, stream_mode="updates")
    ctx = make_ctx()
    _ = [e async for e in adapter.stream({}, ctx)]
    first_id = ctx.run.checkpoints[0]["checkpoint_id"]

    events = [e async for e in adapter.resume_from(first_id, {"x": "new"}, ctx)]

    assert graph.inputs[-1] == {"x": "new", "y": 1}
    assert ctx.run.is_resumed
    assert events[0].data["name"] == "__resume__"
    assert events[0].data["checkpoint"]["checkpoint_id"] == first_id
    assert events[-1].type == StreamEventType.DONE


async def test_resume_from_unknown_id_does_not_run_graph():
    graph = FakeGraph()
    adapter = LangGraphAdapter(graph, stream_mode="updates")

    events = [e async for e in adapter.resume_from("missing", {}, make_ctx())]

    assert [e.type for e in events] == [StreamEventType.ERROR]
    assert graph.inputs == []
