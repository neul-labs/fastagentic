"""Duplicate decorator registrations warn, re-decorating the same function does not."""

import pytest

from fastagentic.decorators import (
    agent_endpoint,
    prompt,
    reset_registries,
    resource,
    tool,
)


@pytest.fixture(autouse=True)
def clean_registries():
    reset_registries()
    yield
    reset_registries()


def test_duplicate_tool_name_warns_and_second_wins():
    def first():
        return 1

    def second():
        return 2

    tool(name="dup")(first)
    with pytest.warns(UserWarning, match="dup"):
        tool(name="dup")(second)
    from fastagentic.decorators import get_tools

    assert get_tools()["dup"][1] is second


def test_same_function_twice_does_not_warn():
    def search():
        return 1

    tool(name="same")(search)
    import warnings

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        tool(name="same")(search)
    assert not record


def test_duplicate_prompt_resource_endpoint_warn():
    def a():
        return "a"

    def b():
        return "b"

    prompt(name="p")(a)
    resource(name="r", uri="file://r")(a)
    agent_endpoint(path="/e", name="e")(a)
    with pytest.warns(UserWarning):
        prompt(name="p")(b)
    with pytest.warns(UserWarning):
        resource(name="r", uri="file://r")(b)
    with pytest.warns(UserWarning):
        agent_endpoint(path="/e", name="e")(b)
