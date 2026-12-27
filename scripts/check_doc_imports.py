#!/usr/bin/env python3
"""Check that every fastagentic import shown in the docs resolves."""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)
FRONT_MATTER = re.compile(r"^---\n.*?\n---\n", re.DOTALL)


def python_blocks(text: str):
    for match in FENCE.finditer(text):
        start_line = text[: match.start()].count("\n") + 2
        block = match.group(1)
        if block.lstrip().startswith("# docs: not-runnable"):
            continue
        yield start_line, block


def check_block(block: str, start_line: int, rel: str, failures: list[str], skipped: list[str]):
    try:
        tree = ast.parse(block)
    except SyntaxError:
        skipped.append(rel)
        return
    for node in ast.walk(tree):
        names: list[tuple[str, str | None]] = []
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("fastagentic"):
            names = [(node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [(alias.name, None) for alias in node.names if alias.name.startswith("fastagentic")]
        for module_name, attr in names:
            line = start_line + getattr(node, "lineno", 1) - 1
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:  # pragma: no cover - depends on env
                failures.append(f"{rel}:{line}: {module_name} ({type(exc).__name__}: {exc})")
                continue
            if attr and not hasattr(module, attr):
                failures.append(f"{rel}:{line}: {module_name}.{attr}")


def main() -> int:
    failures: list[str] = []
    skipped: list[str] = []
    files = sorted((ROOT / "docs").rglob("*.md"))
    files += sorted((ROOT / "documentation" / "docs").rglob("*.md"))
    files.append(ROOT / "README.md")

    for path in files:
        if not path.exists():
            continue
        rel = str(path.relative_to(ROOT))
        text = FRONT_MATTER.sub("", path.read_text(encoding="utf-8"))
        for start_line, block in python_blocks(text):
            check_block(block, start_line, rel, failures, skipped)

    for failure in failures:
        print(failure)
    print(f"failures: {len(failures)}, unparseable blocks skipped: {len(skipped)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
