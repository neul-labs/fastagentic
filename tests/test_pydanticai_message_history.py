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
