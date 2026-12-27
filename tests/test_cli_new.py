"""Tests for ``fastagentic new`` template validation."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fastagentic.cli.main import app
from fastagentic.cli.templates import BUILTIN_TEMPLATES

runner = CliRunner()


@pytest.mark.parametrize("template", ["langraph", "llamaindex"])
def test_new_unknown_template_exits_1_and_creates_no_directory(
    tmp_path: Path, template: str
) -> None:
    result = runner.invoke(
        app,
        ["new", "myapp", "--template", template, "--directory", str(tmp_path)],
    )

    assert result.exit_code == 1
    assert f"Unknown template '{template}'" in result.output
    for valid in BUILTIN_TEMPLATES:
        assert valid in result.output
    assert not (tmp_path / "myapp").exists()


@pytest.mark.parametrize("template", sorted(BUILTIN_TEMPLATES))
def test_new_valid_template_still_works(tmp_path: Path, template: str) -> None:
    result = runner.invoke(
        app,
        ["new", "myapp", "--template", template, "--directory", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    project_dir = tmp_path / "myapp"
    assert (project_dir / "app.py").exists()
    pyproject = (project_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert f"fastagentic[{template}]" in pyproject
    smoke = project_dir / "tests" / "test_app.py"
    assert smoke.exists()
    smoke_text = smoke.read_text(encoding="utf-8")
    assert "/health" in smoke_text
    assert "/mcp/schema" in smoke_text
    for unused in ("models", "endpoints", "config"):
        assert not (project_dir / unused).exists()
