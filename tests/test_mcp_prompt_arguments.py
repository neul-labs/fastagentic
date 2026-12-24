from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastagentic.protocols.mcp import configure_mcp
from fastagentic.types import PromptDefinition


class TestPromptArguments(TestCase):
    def setUp(self):
        app = FastAPI()
        configure_mcp(SimpleNamespace(fastapi=app))
        self.client = TestClient(app)
        self.render = Mock(return_value="hello")
        definition = PromptDefinition(
            name="hello",
            arguments=[{"name": "name", "required": True}, {"name": "style", "required": False}],
        )
        prompts = {"hello": (definition, self.render)}
        registry = patch("fastagentic.protocols.mcp.get_prompts", return_value=prompts)
        registry.start()
        self.addCleanup(registry.stop)

    def test_missing_required_argument(self):
        response = self.client.post("/mcp/prompts/hello", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "Missing required arguments: name"})
        self.render.assert_not_called()

    def test_unknown_arguments_are_sorted(self):
        args = {"name": "Ada", "z": 1, "a": 2}
        response = self.client.post("/mcp/prompts/hello", json={"arguments": args})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "Unexpected arguments: a, z"})
        self.render.assert_not_called()

    def test_non_object_arguments(self):
        for value in (None, [], "name"):
            with self.subTest(value=value):
                response = self.client.post("/mcp/prompts/hello", json={"arguments": value})
                self.assertEqual(response.status_code, 400)
        self.render.assert_not_called()

    def test_optional_argument_can_be_omitted(self):
        response = self.client.post("/mcp/prompts/hello", json={"arguments": {"name": "Ada"}})
        self.assertEqual(response.status_code, 200)
        self.render.assert_called_once_with(name="Ada")
