"""Tests for FastAgentic decorators."""

import inspect
from enum import Enum
from typing import Annotated, Any, Literal
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, model_validator

from fastagentic import App, prompt, resource, tool
from fastagentic.decorators import get_prompts, get_resources, get_tools, reset_registries
from fastagentic.protocols.mcp import configure_mcp
from fastagentic.protocols.mcp_stdio import MCPStdioTransport
from tests.postponed_tools import (
    register_basket_tool,
    register_partial_tools,
    register_pending_tool,
    register_scale_tool,
)


class TestToolDecorator:
    """Tests for the @tool decorator."""

    def teardown_method(self) -> None:
        reset_registries()

    def test_tool_with_postponed_annotations(self) -> None:
        register_scale_tool()

        parameters = get_tools()["scale"][0].parameters
        assert parameters["properties"] == {
            "values": {"type": "array", "items": {"type": "integer"}},
            "factor": {"type": "integer"},
        }
        assert parameters["required"] == ["values"]

    def test_tool_with_unresolved_forward_reference(self) -> None:
        # A local type is not available in the function's module globals.
        class LocalOptions:
            pass

        @tool
        def repeat(count: int, options: "LocalOptions") -> int:
            return count

        assert get_tools()["repeat"][0].parameters["properties"] == {
            "count": {"type": "integer"},
            "options": {"type": "string"},
        }

    def test_unresolved_annotations_preserve_other_postponed_inputs(self) -> None:
        register_partial_tools()
        tools = get_tools()
        assert tools["quote"][0].parameters["properties"] == {"count": {"type": "integer"}}
        assert tools["discount"][0].parameters["properties"] == {
            "values": {"type": "array", "items": {"type": "integer"}},
            "amount": {"type": "string"},
        }

    def test_model_with_unresolved_field_still_registers(self) -> None:
        register_pending_tool()
        schema = get_tools()["submit"][0].parameters
        assert schema["properties"] == {"count": {"type": "integer"}, "order": {"type": "string"}}
        assert schema["required"] == ["count", "order"]

    def test_nested_model_references_resolve_from_tool_schema(self) -> None:
        register_basket_tool()
        schema = get_tools()["total"][0].parameters

        def resolve(node: dict[str, Any]) -> dict[str, Any]:
            if "$ref" not in node:
                return node
            target = schema
            for part in node["$ref"].removeprefix("#/").split("/"):
                target = target[part]
            return target

        properties = schema["properties"]
        for param in (properties["basket"], properties["extras"]["items"]):
            item = resolve(resolve(param)["properties"]["item"])
            assert item["properties"]["quantity"]["type"] == "integer"

    def test_parameter_schemas_keep_type_details(self) -> None:
        class Color(Enum):
            RED = "red"
            BLUE = "blue"

        @tool
        def search(
            color: Color,
            limit: int | None = None,
            order: Literal["a", "b"] = "a",
            page: Annotated[int, Field(description="d")] = 1,
        ) -> str:
            return "ok"

        schema = get_tools()["search"][0].parameters
        assert schema["properties"] == {
            "color": {"type": "string", "enum": ["red", "blue"], "title": "Color"},
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "order": {"type": "string", "enum": ["a", "b"]},
            "page": {"type": "integer", "description": "d"},
        }
        assert schema["required"] == ["color"]

    def test_optional_enum_reference_resolves_from_tool_schema(self) -> None:
        class Color(Enum):
            RED = "red"
            BLUE = "blue"

        @tool
        def paint(color: Color | None = None) -> str:
            return "ok"

        schema = get_tools()["paint"][0].parameters
        reference = schema["properties"]["color"]["anyOf"][0]["$ref"]
        target = schema
        for part in reference.removeprefix("#/").split("/"):
            target = target[part]
        assert target["enum"] == ["red", "blue"]

    def test_type_without_json_schema_falls_back_to_string(self) -> None:
        class Connection:
            pass

        @tool
        def query(connection: Connection) -> str:
            return "ok"

        schema = get_tools()["query"][0].parameters
        assert schema["properties"] == {"connection": {"type": "string"}}

    async def test_direct_calls_keep_typed_inputs_and_async_registration(self) -> None:
        validations: list[int] = []

        class Payload(BaseModel):
            value: int

            @model_validator(mode="after")
            def record(self) -> "Payload":
                validations.append(self.value)
                return self

        @tool
        async def read(payload: Payload) -> int:
            return payload.value

        payload = Payload(value=7)
        assert await read(payload=payload) == 7
        assert validations == [7]
        assert inspect.iscoroutinefunction(get_tools()["read"][1])

    def test_http_tool_receives_nested_models(self) -> None:
        register_basket_tool()
        app = App()
        configure_mcp(app, path_prefix="/mcp")
        arguments = {"basket": {"item": {"quantity": 2}}, "extras": [{"item": {"quantity": 3}}]}
        with TestClient(app.fastapi) as client:
            response = client.post("/mcp/tools/total", json={"arguments": arguments})
        assert response.status_code == 200
        assert response.json()["content"][0]["text"] == "5"

    def test_invalid_model_argument_returns_client_error(self) -> None:
        register_basket_tool()
        app = App()
        configure_mcp(app)
        arguments = {"basket": {"item": {"quantity": "invalid"}}, "extras": []}
        with TestClient(app.fastapi) as client:
            response = client.post("/mcp/tools/total", json={"arguments": arguments})
        assert response.status_code == 400
        assert response.json() == {"error": "Invalid tool argument: basket"}

    def test_validation_error_inside_tool_remains_internal(self) -> None:
        class Request(BaseModel):
            count: int

        @tool
        def broken(payload: Request) -> None:
            Request.model_validate({})

        app = App()
        configure_mcp(app)
        with TestClient(app.fastapi) as client:
            response = client.post(
                "/mcp/tools/broken", json={"arguments": {"payload": {"count": 1}}}
            )
        assert response.status_code == 500

    async def test_stdio_tool_receives_nested_models(self) -> None:
        register_basket_tool()
        transport = MCPStdioTransport(App())
        send = AsyncMock()
        transport._send_result = send  # type: ignore[method-assign]
        arguments = {"basket": {"item": {"quantity": 2}}, "extras": [{"item": {"quantity": 3}}]}
        await transport._handle_tools_call(1, {"name": "total", "arguments": arguments})
        send.assert_awaited_once_with(1, {"content": [{"type": "text", "text": "5"}]})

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
