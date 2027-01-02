"""Checkpoint message history must restore as ModelMessage objects (#39)."""

import json

import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.messages import ModelRequest, ModelResponse  # noqa: E402
from pydantic_ai.models.test import TestModel  # noqa: E402

from fastagentic.adapters.pydanticai import PydanticAIAdapter  # noqa: E402


def _part_texts(messages):
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(getattr(part, "content", None), str)
    ]


@pytest.mark.asyncio
async def test_checkpoint_messages_round_trip_as_model_messages():
    agent = Agent(TestModel(custom_output_text="hello"))
    result = await agent.run("hi there")

    serialized = PydanticAIAdapter._serialize_messages(result)
    # Checkpoint data must be plain JSON-safe dicts, not role/content stubs,
    # and restore must work from the JSON round-tripped form a store holds.
    stored = json.loads(json.dumps(serialized))
    assert stored
    assert all("parts" in message for message in stored)

    restored = PydanticAIAdapter._restore_messages(stored)
    assert len(restored) == len(result.all_messages())
    assert all(isinstance(m, (ModelRequest, ModelResponse)) for m in restored)
    assert _part_texts(restored) == _part_texts(result.all_messages())
    assert "hi there" in _part_texts(restored)

    # The restored history is accepted by a follow-up run.
    follow_up = await agent.run("again", message_history=restored)
    assert follow_up.output == "hello"


def test_restore_empty_and_legacy_checkpoints():
    assert PydanticAIAdapter._restore_messages([]) == []
    assert PydanticAIAdapter._restore_messages(None) == []
    # Pre-#39 checkpoints stored role/content dicts; they cannot be restored
    # as ModelMessage objects, so resume starts with an empty history
    # instead of passing dicts to agent.run().
    legacy = [{"role": "unknown", "content": "ModelRequest(...)"}]
    assert PydanticAIAdapter._restore_messages(legacy) == []


def _ctx():
    from fastagentic.context import AgentContext, RunContext

    return AgentContext(run=RunContext(run_id="test", endpoint="/chat"), app=None)


@pytest.mark.asyncio
async def test_invoke_twice_resumes_from_first_checkpoint():
    agent = Agent(TestModel(custom_output_text="hello"))
    adapter = PydanticAIAdapter(agent)
    ctx = _ctx()

    first = await adapter.invoke("first question", ctx)
    assert first == "hello"
    assert len(ctx.run.checkpoints) == 1
    first_checkpoint = json.loads(json.dumps(ctx.run.checkpoints[0]))
    assert first_checkpoint["context"]["result"] == "hello"
    assert "first question" in _part_texts(
        PydanticAIAdapter._restore_messages(first_checkpoint["messages"])
    )

    # Second invoke on the same context resumes from the saved checkpoint;
    # the history it receives must include the first exchange, which the
    # second checkpoint then carries alongside the new prompt.
    second = await adapter.invoke("second question", ctx)
    assert second == "hello"
    assert len(ctx.run.checkpoints) == 2
    second_texts = _part_texts(
        PydanticAIAdapter._restore_messages(ctx.run.checkpoints[1]["messages"])
    )
    assert "first question" in second_texts
    assert "second question" in second_texts
    assert second_texts.count("hello") >= 2


@pytest.mark.asyncio
async def test_stream_completes_and_checkpoints():
    from fastagentic.types import StreamEventType

    agent = Agent(TestModel(custom_output_text="hello"))
    adapter = PydanticAIAdapter(agent)
    ctx = _ctx()

    events = [event async for event in adapter.stream("hi there", ctx)]
    types = [event.type for event in events]
    assert StreamEventType.ERROR not in types
    assert types[-1] == StreamEventType.DONE
    assert events[-1].data["result"] == "hello"
    tokens = [e.data["content"] for e in events if e.type == StreamEventType.TOKEN]
    assert "".join(tokens) == "hello"
    assert len(ctx.run.checkpoints) == 1
    restored = PydanticAIAdapter._restore_messages(ctx.run.checkpoints[0]["messages"])
    assert "hi there" in _part_texts(restored)


@pytest.mark.asyncio
async def test_stream_with_tools_checkpoints_after_tool():
    from fastagentic.types import StreamEventType

    agent = Agent(TestModel(custom_output_text="hello"))

    @agent.tool_plain
    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"hi {name}"

    adapter = PydanticAIAdapter(agent)
    ctx = _ctx()

    events = [event async for event in adapter.stream_with_tools("greet please", ctx)]
    types = [event.type for event in events]
    assert StreamEventType.ERROR not in types
    assert StreamEventType.TOOL_CALL in types
    assert StreamEventType.TOOL_RESULT in types
    assert types[-1] == StreamEventType.DONE
    assert events[-1].data["result"] == "hello"

    tool_checkpoints = [
        cp for cp in ctx.run.checkpoints if cp.get("state", {}).get("step") == "tool_complete"
    ]
    assert len(tool_checkpoints) == 1
    assert tool_checkpoints[0]["state"]["tool_name"] == "greet"
    # The tool-complete checkpoint history restores as ModelMessage objects
    # covering the prompt, the tool call and the tool return.
    restored = PydanticAIAdapter._restore_messages(
        json.loads(json.dumps(tool_checkpoints[0]["messages"]))
    )
    assert restored
    assert all(isinstance(m, (ModelRequest, ModelResponse)) for m in restored)
    part_types = [type(part).__name__ for m in restored for part in m.parts]
    assert "ToolCallPart" in part_types
    assert "ToolReturnPart" in part_types
    assert "greet please" in _part_texts(restored)

    tokens = [e.data["content"] for e in events if e.type == StreamEventType.TOKEN]
    assert "".join(tokens) == "hello"

    # The tool-complete checkpoint is genuinely resumable, not just
    # restorable: seed a fresh context with it and invoke once more.
    resumed_ctx = _ctx()
    resumed_ctx.run.add_checkpoint(json.loads(json.dumps(tool_checkpoints[0])))
    assert await adapter.invoke("again please", resumed_ctx) == "hello"
    resumed_texts = _part_texts(
        PydanticAIAdapter._restore_messages(resumed_ctx.run.checkpoints[-1]["messages"])
    )
    assert "greet please" in resumed_texts
    assert "again please" in resumed_texts

    final_checkpoint = ctx.run.checkpoints[-1]
    assert final_checkpoint["state"] == {"completed": True}
    assert final_checkpoint["context"]["result"] == "hello"
