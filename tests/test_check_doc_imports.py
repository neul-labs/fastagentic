"""Tests for scripts/check_doc_imports.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_doc_imports.py"


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_doc_imports", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_doc_imports"] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def test_valid_fastagentic_and_third_party_imports_pass(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "ok.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "# Valid example\n\n"
        "```python\n"
        "import fastagentic\n"
        "import fastagentic.hooks\n"
        "from fastagentic import App, tool\n"
        "from fastagentic.protocols import mcp\n"
        "from imaginary_third_party_pkg import DoesNotNeedToBeInstalled\n"
        "```\n",
        encoding="utf-8",
    )

    result = checker.check_markdown_files(tmp_path, [doc])
    assert result.files_checked == 1
    assert result.blocks_checked == 1
    assert result.blocks_unparseable == 0
    assert result.blocks_allowlisted == 0
    assert result.imports_checked == 5
    assert result.failures == []


def test_broken_imports_report_file_line_and_name(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "broken.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "# Broken imports\n\n"
        "```python\n"
        "from fastagentic import App, DefinitelyMissingSymbol\n"
        "import fastagentic.no_such_module\n"
        "from fastagentic.no_such_pkg import Ghost\n"
        "```\n",
        encoding="utf-8",
    )

    result = checker.check_markdown_files(tmp_path, [doc])
    assert result.failures is not None
    got = [(f.path.as_posix(), f.line, f.name) for f in result.failures]
    assert got == [
        ("docs/broken.md", 4, "fastagentic.DefinitelyMissingSymbol"),
        ("docs/broken.md", 5, "fastagentic.no_such_module"),
        ("docs/broken.md", 6, "fastagentic.no_such_pkg.Ghost"),
    ]


def test_allowlist_marker_skips_pseudocode_block(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "pseudo.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "```python\n# docs: not-runnable\nfrom fastagentic.hypothetical import FutureAPI\n```\n",
        encoding="utf-8",
    )

    result = checker.check_markdown_files(tmp_path, [doc])
    assert result.blocks_checked == 0
    assert result.blocks_allowlisted == 1
    assert result.failures == []


def test_unparseable_block_is_skipped_and_counted(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "bad_syntax.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "```python\nfrom fastagentic import (\n    App,\n```\n",
        encoding="utf-8",
    )

    result = checker.check_markdown_files(tmp_path, [doc])
    assert result.blocks_checked == 0
    assert result.blocks_unparseable == 1
    assert result.failures == []


def test_top_level_await_snippet_still_checks_imports(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "async_doc.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "```python\n"
        "from fastagentic import MissingAsyncHelper\n\n"
        "result = await MissingAsyncHelper()\n"
        "```\n",
        encoding="utf-8",
    )

    result = checker.check_markdown_files(tmp_path, [doc])
    assert result.blocks_unparseable == 0
    assert result.blocks_checked == 1
    assert result.failures is not None
    assert [(f.path.as_posix(), f.line, f.name) for f in result.failures] == [
        ("docs/async_doc.md", 2, "fastagentic.MissingAsyncHelper"),
    ]


def test_non_python_fences_are_ignored(tmp_path: Path) -> None:
    doc = tmp_path / "README.md"
    doc.write_text(
        "```bash\nfrom fastagentic import NotPython\n```\n",
        encoding="utf-8",
    )

    result = checker.check_markdown_files(tmp_path, [doc])
    assert result.blocks_checked == 0
    assert result.failures == []


def test_main_cli_exit_codes_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (tmp_path / "README.md").write_text(
        "```python\nfrom fastagentic import App\n```\n",
        encoding="utf-8",
    )
    (docs_dir / "guide.md").write_text(
        "```python\nfrom fastagentic import MissingFromGuide\n```\n",
        encoding="utf-8",
    )

    exit_code = checker.main(["--root", str(tmp_path)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "docs/guide.md:2: fastagentic.MissingFromGuide" in captured.out
    assert "1 failure(s)." in captured.err

    (docs_dir / "guide.md").write_text(
        "```python\nfrom fastagentic import App\n```\n",
        encoding="utf-8",
    )
    exit_code_ok = checker.main(["--root", str(tmp_path)])
    captured_ok = capsys.readouterr()
    assert exit_code_ok == 0
    assert captured_ok.out == ""
    assert "0 failure(s)." in captured_ok.err
