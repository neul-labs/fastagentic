"""LangChainAdapter.invoke stores a usable result in its final checkpoint."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from pydantic import BaseModel

from fastagentic import App
from fastagentic.context import AgentContext, RunContext


class Booking(BaseModel):
    day: date
    seats: int


async def _invoke(result: Any) -> tuple[Any, list[dict[str, Any]]]:
    """Run an adapter whose chain returns ``result``; return the output and checkpoints."""
    pytest.importorskip("langchain_core")
    from langchain_core.runnables import RunnableLambda

    from fastagentic.adapters.langchain import LangChainAdapter

    ctx = AgentContext(run=RunContext(run_id="r1", endpoint="/x"), app=App())
    adapter = LangChainAdapter(RunnableLambda(lambda _input: result))
    returned = await adapter.invoke("hi", ctx)
    return returned, ctx.run.checkpoints


async def test_invoke_checkpoints_message_content_and_type():
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage

    message = AIMessage(content="Booked", id="demo-1")

    returned, checkpoints = await _invoke(message)

    assert returned is message
    assert len(checkpoints) == 1
    assert checkpoints[0]["state"] == {"completed": True}
    assert checkpoints[0]["context"]["result"] == {"output": "Booked", "type": "ai"}


async def test_invoke_checkpoints_pydantic_model_as_json():
    booking = Booking(day=date(2026, 12, 28), seats=2)

    returned, checkpoints = await _invoke(booking)

    assert returned is booking
    assert len(checkpoints) == 1
    assert checkpoints[0]["state"] == {"completed": True}
    assert checkpoints[0]["context"]["result"] == {"day": "2026-12-28", "seats": 2}


async def test_invoke_checkpoints_plain_string_as_output():
    result = "Booked"

    returned, checkpoints = await _invoke(result)

    assert returned is result
    assert len(checkpoints) == 1
    assert checkpoints[0]["state"] == {"completed": True}
    assert checkpoints[0]["context"]["result"] == {"output": "Booked"}


async def test_invoke_checkpoints_dict_unchanged():
    result = {"seats": 2}

    returned, checkpoints = await _invoke(result)

    assert returned is result
    assert len(checkpoints) == 1
    assert checkpoints[0]["state"] == {"completed": True}
    assert checkpoints[0]["context"]["result"] == {"seats": 2}
