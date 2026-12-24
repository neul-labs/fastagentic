"""Shared formatting of MCP tool results for HTTP and stdio transports."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel


def format_tool_result(result: Any) -> dict[str, Any]:
    """Format a tool result as MCP content (plus structuredContent).

    Strings stay plain text. Dicts, lists and Pydantic models are
    JSON-encoded into the text entry so clients always receive a valid
    ``text`` string, and the JSON-able value is also returned as
    ``structuredContent``. Other values fall back to ``str()``.
    """
    if isinstance(result, str):
        return {"content": [{"type": "text", "text": result}]}

    if isinstance(result, BaseModel):
        value: Any = result.model_dump(mode="json")
    elif isinstance(result, (dict, list)):
        value = result
    else:
        return {"content": [{"type": "text", "text": str(result)}]}

    return {
        "content": [{"type": "text", "text": json.dumps(value, default=str)}],
        "structuredContent": value,
    }
