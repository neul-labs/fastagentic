#!/usr/bin/env python3
"""Verify that every ``fastagentic`` import in documentation resolves.

Walks ``README.md``, ``docs/**/*.md``, and ``documentation/docs/**/*.md`` (or
paths passed on the command line), extracts fenced Python code blocks, parses
them with :mod:`ast`, and resolves each ``fastagentic`` import via
:func:`importlib.import_module` and :func:`hasattr`.

Blocks whose first non-empty line starts with ``# docs: not-runnable`` are
skipped as intentional pseudo-code. Blocks that do not parse are skipped and
counted in the summary.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

ALLOWLIST_MARKER = "# docs: not-runnable"
_FENCE_OPEN_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})[ \t]*([^\r\n]*)$")
_PYTHON_LANGS = frozenset({"python", "py"})


@dataclass(frozen=True)
class CodeBlock:
    """A fenced Python code block extracted from a Markdown file."""

    path: Path
    start_line: int  # 1-based line number of the first code line inside the fence
    code: str


@dataclass(frozen=True)
class ImportFailure:
    """A ``fastagentic`` import in docs that failed to resolve."""

    path: Path
    line: int
    name: str
    reason: str


@dataclass
class CheckResult:
    """Summary of checking documentation files."""

    files_checked: int = 0
    blocks_checked: int = 0
    blocks_allowlisted: int = 0
    blocks_unparseable: int = 0
    imports_checked: int = 0
    failures: list[ImportFailure] | None = None

    def __post_init__(self) -> None:
        if self.failures is None:
            self.failures = []


def discover_markdown_files(root: Path, paths: list[Path] | None = None) -> list[Path]:
    """Return sorted Markdown files to scan."""
    if paths:
        found: list[Path] = []
        for raw in paths:
            p = raw if raw.is_absolute() else root / raw
            if p.is_dir():
                found.extend(sorted(p.rglob("*.md")))
            elif p.is_file():
                found.append(p)
        return sorted(dict.fromkeys(found))

    candidates: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        candidates.append(readme)
    for tree in (root / "docs", root / "documentation" / "docs"):
        if tree.is_dir():
            candidates.extend(sorted(tree.rglob("*.md")))
    return sorted(dict.fromkeys(candidates))


def extract_python_blocks(path: Path, text: str) -> list[CodeBlock]:
    """Extract fenced ``python`` / ``py`` code blocks with 1-based line numbers."""
    blocks: list[CodeBlock] = []
    lines = text.splitlines()
    idx = 0
    total = len(lines)

    while idx < total:
        match = _FENCE_OPEN_RE.match(lines[idx])
        if not match:
            idx += 1
            continue

        fence = match.group(2)
        fence_char = fence[0]
        fence_len = len(fence)
        info = match.group(3).strip()
        lang = info.split()[0].lower() if info else ""

        close_re = re.compile(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")
        body_start = idx + 1
        end = body_start
        while end < total and not close_re.match(lines[end]):
            end += 1

        if lang in _PYTHON_LANGS:
            body = "\n".join(lines[body_start:end])
            blocks.append(CodeBlock(path=path, start_line=body_start + 1, code=body))

        idx = end + 1

    return blocks


def is_allowlisted(code: str) -> bool:
    """Return True if the block starts with the allow-list comment."""
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return stripped.lower().startswith(ALLOWLIST_MARKER)
    return False


def parse_block_ast(code: str) -> tuple[ast.AST, int] | None:
    """Parse a Python code block, falling back to an async wrapper for top-level await.

    Returns ``(tree, line_offset)`` where ``line_offset`` is added to AST node
    line numbers to map back to the block's 1-based lines, or ``None`` if the
    block is not valid Python syntax.
    """
    dedented = textwrap.dedent(code)
    try:
        return ast.parse(dedented), 0
    except SyntaxError as exc:
        if "await" in (exc.msg or ""):
            wrapped = "async def _doc_snippet():\n" + textwrap.indent(dedented, "    ")
            try:
                return ast.parse(wrapped), -1
            except SyntaxError:
                return None
        return None


def _is_fastagentic_name(module_name: str) -> bool:
    return module_name == "fastagentic" or module_name.startswith("fastagentic.")


def _is_optional_third_party_missing(exc: ModuleNotFoundError) -> bool:
    missing = exc.name or ""
    return bool(missing) and not _is_fastagentic_name(missing)


def _check_import_target(
    path: Path,
    line: int,
    module_name: str,
    attr_name: str | None = None,
) -> ImportFailure | None:
    """Verify ``module_name`` (and optional ``attr_name``) resolves."""
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if _is_optional_third_party_missing(exc):
            return None
        target = f"{module_name}.{attr_name}" if attr_name else module_name
        return ImportFailure(path=path, line=line, name=target, reason=str(exc))
    except ImportError as exc:
        target = f"{module_name}.{attr_name}" if attr_name else module_name
        return ImportFailure(path=path, line=line, name=target, reason=str(exc))

    if attr_name is None or attr_name == "*":
        return None

    if hasattr(mod, attr_name):
        return None

    # Allow ``from fastagentic.pkg import submod`` where submod is a submodule.
    submodule_name = f"{module_name}.{attr_name}"
    try:
        importlib.import_module(submodule_name)
        return None
    except ModuleNotFoundError as exc:
        if _is_optional_third_party_missing(exc):
            return None
        return ImportFailure(
            path=path,
            line=line,
            name=submodule_name,
            reason=f"{module_name!r} has no attribute or submodule {attr_name!r}",
        )
    except ImportError as exc:
        return ImportFailure(path=path, line=line, name=submodule_name, reason=str(exc))


def check_markdown_files(root: Path, files: list[Path]) -> CheckResult:
    """Check all ``fastagentic`` imports across ``files``."""
    result = CheckResult()
    assert result.failures is not None

    for md_file in files:
        result.files_checked += 1
        text = md_file.read_text(encoding="utf-8")
        try:
            display_path = md_file.relative_to(root)
        except ValueError:
            display_path = md_file

        for block in extract_python_blocks(display_path, text):
            if is_allowlisted(block.code):
                result.blocks_allowlisted += 1
                continue

            parsed = parse_block_ast(block.code)
            if parsed is None:
                result.blocks_unparseable += 1
                continue

            tree, line_offset = parsed
            result.blocks_checked += 1

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    file_line = block.start_line + node.lineno - 1 + line_offset
                    for alias in node.names:
                        if not _is_fastagentic_name(alias.name):
                            continue
                        result.imports_checked += 1
                        failure = _check_import_target(display_path, file_line, alias.name)
                        if failure is not None:
                            result.failures.append(failure)
                elif isinstance(node, ast.ImportFrom):
                    if node.level != 0 or not node.module:
                        continue
                    if not _is_fastagentic_name(node.module):
                        continue
                    file_line = block.start_line + node.lineno - 1 + line_offset
                    for alias in node.names:
                        result.imports_checked += 1
                        failure = _check_import_target(
                            display_path,
                            file_line,
                            node.module,
                            alias.name,
                        )
                        if failure is not None:
                            result.failures.append(failure)

    result.failures.sort(key=lambda f: (str(f.path), f.line, f.name))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that every fastagentic import in docs resolves.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Optional Markdown files or directories to check (default: README.md, docs/, documentation/docs/).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root used for default discovery and relative paths.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    files = discover_markdown_files(root, args.paths or None)
    result = check_markdown_files(root, files)
    assert result.failures is not None

    for failure in result.failures:
        print(f"{failure.path.as_posix()}:{failure.line}: {failure.name}")

    print(
        f"Checked {result.imports_checked} fastagentic imports across "
        f"{result.blocks_checked} Python blocks in {result.files_checked} files "
        f"(skipped {result.blocks_unparseable} unparseable, "
        f"{result.blocks_allowlisted} allow-listed): "
        f"{len(result.failures)} failure(s).",
        file=sys.stderr,
    )
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
