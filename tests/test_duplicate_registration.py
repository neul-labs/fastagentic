"""Tests for duplicate decorator registration warnings."""

import warnings

import pytest

from fastagentic import agent_endpoint, prompt, resource, tool
from fastagentic.decorators import reset_registries


@pytest.fixture(autouse=True)
def _clean_registries():
    reset_registries()
    yield
    reset_registries()


def test_duplicate_tool_name_warns_and_second_wins():
    @tool(name="dup_tool")
    def first(x: int) -> str:
        return "first"

    with pytest.warns(UserWarning, match="Tool 'dup_tool' is already registered"):

        @tool(name="dup_tool")
        def second(x: int) -> str:
            return "second"

    from fastagentic.decorators import get_tools

    assert get_tools()["dup_tool"][1].__name__ == "second"
    assert second(1) == "second"


def test_same_function_twice_does_not_warn():
    def impl(x: int) -> str:
        return "same"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tool(name="same_tool")(impl)
        tool(name="same_tool")(impl)

    assert caught == []


def test_duplicate_resource_warns():
    @resource(name="dup_res")
    def first() -> str:
        return "a"

    with pytest.warns(UserWarning, match="Resource 'dup_res' is already registered"):

        @resource(name="dup_res")
        def second() -> str:
            return "b"


def test_duplicate_prompt_warns():
    @prompt(name="dup_prompt")
    def first() -> str:
        return "a"

    with pytest.warns(UserWarning, match="Prompt 'dup_prompt' is already registered"):

        @prompt(name="dup_prompt")
        def second() -> str:
            return "b"


def test_duplicate_endpoint_warns():
    @agent_endpoint(path="/dup")
    async def first() -> str:
        return "a"

    with pytest.warns(UserWarning, match="Endpoint '/dup' is already registered"):

        @agent_endpoint(path="/dup")
        async def second() -> str:
            return "b"
