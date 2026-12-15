from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def app_dir(tmp_path: Path) -> Path:
    root = tmp_path / "a project with spaces"
    root.mkdir()
    (root / "demo.py").write_text(
        "from fastagentic import App, tool\n"
        "app = App(title='Test MCP app')\n"
        "@tool(name='greet', description='Greet a person')\n"
        "async def greet(name: str) -> str:\n"
        "    return f'Hello, {name}!'\n",
        encoding="utf-8",
    )
    return root


def _cli(root: Path, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from fastagentic.cli import app; app()", "mcp", *args],
        cwd=root,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )


@pytest.mark.parametrize("command", ["serve", "stdio"])
def test_mcp_stdio_uses_stdout_only_for_jsonrpc(app_dir: Path, command: str) -> None:
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "regression", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "greet", "arguments": {"name": "Windows"}},
        },
    ]
    result = _cli(
        app_dir, command, "demo:app", stdin="".join(json.dumps(m) + "\n" for m in messages)
    )
    assert result.returncode == 0, result.stderr
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2, 3]
    assert replies[0]["result"]["protocolVersion"] == "2025-11-25"
    assert [tool["name"] for tool in replies[1]["result"]["tools"]] == ["greet"]
    assert replies[2]["result"]["content"][0]["text"] == "Hello, Windows!"


@pytest.mark.parametrize("command", ["serve", "stdio"])
def test_mcp_stdio_start_failure_reports_to_stderr(app_dir: Path, command: str) -> None:
    result = _cli(app_dir, command, "not_found:app")
    assert result.returncode != 0
    assert result.stdout == ""
    assert "not_found" in result.stderr


def test_mcp_local_commands_load_explicit_app(app_dir: Path) -> None:
    validation = _cli(app_dir, "validate", "demo:app")
    assert validation.returncode == 0, validation.stdout + validation.stderr
    exported = _cli(app_dir, "export", "demo:app", "--output", "manifest.json")
    assert exported.returncode == 0, exported.stdout + exported.stderr
    manifest = json.loads((app_dir / "manifest.json").read_text(encoding="utf-8"))
    assert [tool["name"] for tool in manifest["tools"]] == ["greet"]
    (app_dir / "input.json").write_text('{"name":"Windows"}', encoding="utf-8")
    result = _cli(app_dir, "call", "greet", "demo:app", "--file", "input.json")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Hello, Windows!" in result.stdout
