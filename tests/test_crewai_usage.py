"""CrewAI token accounting without the optional framework or a live model."""

import importlib.util
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from fastagentic.adapters.crewai import CrewAIAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.types import StreamEventType


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["invoke", "polling", "events", "verbose"])
@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            SimpleNamespace(
                raw="ok",
                token_usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            (10, 5, 15),
        ),
        (SimpleNamespace(raw="legacy"), (0, 0, 0)),
        (SimpleNamespace(raw="none", token_usage=None), (0, 0, 0)),
        (
            SimpleNamespace(raw="partial", token_usage=SimpleNamespace(prompt_tokens=None)),
            (0, 0, 0),
        ),
    ],
)
async def test_usage_recorded_once_per_kickoff(monkeypatch, mode, result, expected):
    # A real run context, but no dependency on the optional CrewAI package.
    ctx = AgentContext(run=RunContext(run_id="test", endpoint="/crew"), app=None)
    crew = SimpleNamespace(agents=[], tasks=[], kickoff=Mock(return_value=result), verbose=False)
    adapter = CrewAIAdapter(crew, checkpoint_tasks=False)

    if mode in ("polling", "events"):
        original_find_spec = importlib.util.find_spec
        events = ModuleType("crewai.events")
        events.__spec__ = ModuleSpec("crewai.events", loader=None)
        events.crewai_event_bus = SimpleNamespace(off=Mock())
        crewai = ModuleType("crewai")
        crewai.events = events
        monkeypatch.setitem(sys.modules, "crewai", crewai)
        monkeypatch.setitem(sys.modules, "crewai.events", events)

        def find_spec(name, *args, **kwargs):
            if name == "crewai.events":
                return events.__spec__ if mode == "events" else None
            if name == "crewai.utilities.events":
                return None
            return original_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", find_spec)

    if mode == "invoke":
        assert await adapter.invoke({}, ctx) is result
    else:
        stream = adapter.stream_verbose if mode == "verbose" else adapter.stream
        completed = False
        async for event in stream({}, ctx):
            if event.type == StreamEventType.DONE:
                # Accounting must already be available when completion is observed.
                assert (
                    ctx.usage.input_tokens,
                    ctx.usage.output_tokens,
                    ctx.usage.total_tokens,
                ) == expected
                completed = True
        assert completed, "stream never completed"
        assert crew.verbose is False

    crew.kickoff.assert_called_once_with(inputs={})
    assert (ctx.usage.input_tokens, ctx.usage.output_tokens, ctx.usage.total_tokens) == expected


@pytest.mark.asyncio
async def test_usage_accumulates_with_existing_counts():
    ctx = AgentContext(run=RunContext(run_id="test", endpoint="/crew"), app=None)
    ctx.usage.input_tokens = 3
    ctx.usage.output_tokens = 2
    ctx.usage.total_tokens = 5
    result = SimpleNamespace(
        raw="ok",
        token_usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    crew = SimpleNamespace(agents=[], tasks=[], kickoff=Mock(return_value=result))
    adapter = CrewAIAdapter(crew, checkpoint_tasks=False)

    await adapter.invoke({}, ctx)

    assert (ctx.usage.input_tokens, ctx.usage.output_tokens, ctx.usage.total_tokens) == (13, 7, 20)
