"""Tool definitions with postponed annotations for decorator tests."""

from __future__ import annotations

from fastagentic import tool


def register_scale_tool() -> None:
    """Register at test time so importing this module does not modify the registry."""

    @tool
    async def scale(values: list[int], factor: int = 1) -> list[int]:
        return [value * factor for value in values]
