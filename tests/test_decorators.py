"""Tests for FastAgentic decorators."""

from collections.abc import Callable, Iterator, Mapping

import pytest

from fastagentic import agent_endpoint, prompt, resource, tool
from fastagentic.decorators import (
    get_endpoints,
    get_prompts,
    get_resources,
    get_tools,
    reset_registries,
)


@pytest.fixture(autouse=True)
def clean_registries() -> Iterator[None]:
    reset_registries()
    yield
    reset_registries()


class TestToolDecorator:
    """Tests for the @tool decorator."""

    def test_tool_with_args(self) -> None:
        """Test tool decorator with arguments."""

        @tool(name="test_tool", description="A test tool")
        async def my_tool(x: int, y: str) -> str:
            return f"{x}: {y}"

        tools = get_tools()
        assert "test_tool" in tools

        defn, func = tools["test_tool"]
        assert defn.name == "test_tool"
        assert defn.description == "A test tool"
        assert "x" in defn.parameters["properties"]
        assert "y" in defn.parameters["properties"]

    def test_tool_without_args(self) -> None:
        """Test tool decorator without arguments."""

        @tool
        async def simple_tool(text: str) -> str:
            """A simple tool."""
            return text.upper()

        tools = get_tools()
        assert "simple_tool" in tools

        defn, _ = tools["simple_tool"]
        assert defn.name == "simple_tool"
        assert defn.description == "A simple tool."


class TestResourceDecorator:
    """Tests for the @resource decorator."""

    def test_resource_decorator(self) -> None:
        """Test resource decorator."""

        @resource(
            name="test_resource",
            uri="items/{item_id}",
            description="Get an item",
            cache_ttl=60,
        )
        async def get_item(item_id: str) -> dict[str, str]:
            return {"id": item_id}

        resources = get_resources()
        assert "test_resource" in resources

        defn, _ = resources["test_resource"]
        assert defn.name == "test_resource"
        assert defn.uri == "items/{item_id}"
        assert defn.cache_ttl == 60


class TestPromptDecorator:
    """Tests for the @prompt decorator."""

    def test_prompt_decorator(self) -> None:
        """Test prompt decorator."""

        @prompt(name="test_prompt", description="A test prompt")
        def my_prompt(context: str) -> str:
            return f"Context: {context}"

        prompts = get_prompts()
        assert "test_prompt" in prompts

        defn, func = prompts["test_prompt"]
        assert defn.name == "test_prompt"
        assert defn.description == "A test prompt"
        assert len(defn.arguments) == 1
        assert defn.arguments[0]["name"] == "context"


Handler = Callable[[], str]


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize(
    ("register", "get_registry", "key"),
    [
        (tool(name="search"), get_tools, "search"),
        (resource(name="search"), get_resources, "search"),
        (prompt(name="search"), get_prompts, "search"),
        (agent_endpoint("/search"), get_endpoints, "/search"),
    ],
)
def test_duplicate_registration(
    register: Callable[[Handler], Handler],
    get_registry: Callable[[], Mapping[str, tuple[object, Handler]]],
    key: str,
) -> None:
    def first() -> str:
        return "first"

    def second() -> str:
        return "second"

    register(first)
    register(first)
    assert get_registry()[key][1] is first

    with pytest.warns(UserWarning) as caught:
        register(second)

    assert len(caught) == 1
    assert caught[0].filename == __file__
    original = f"{first.__module__}.{first.__qualname__}"
    assert f"'{key}' is already registered by {original}; replacing it" in str(caught[0].message)
    assert get_registry()[key][1] is second


@pytest.mark.parametrize("register", [tool, resource, prompt])
def test_bare_decorator_warning_points_to_caller(register: Callable[[Handler], Handler]) -> None:
    def make_search() -> Handler:
        def search() -> str:
            return "result"

        return search

    register(make_search())
    with pytest.warns(UserWarning, match="'search'") as caught:
        register(make_search())

    assert len(caught) == 1
    assert caught[0].filename == __file__


@pytest.mark.filterwarnings("error::UserWarning")
def test_same_name_in_separate_registries_and_paths() -> None:
    @tool(name="search")
    def find_items() -> None: ...

    @resource(name="search")
    def items() -> None: ...

    @prompt(name="search")
    def query() -> None: ...

    @agent_endpoint("/items", name="search")
    def search_items() -> None: ...

    @agent_endpoint("/tickets", name="search")
    def search_tickets() -> None: ...

    assert set(get_endpoints()) == {"/items", "/tickets"}
