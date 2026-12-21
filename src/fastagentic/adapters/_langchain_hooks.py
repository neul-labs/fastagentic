"""Dispatch FastAgentic hooks from inside LangChain and LangGraph runs.

LangChain awaits async callback handlers before it calls a model or a tool,
and re-raises their errors when ``raise_error`` is set. That makes a
callback handler a real gate: a hook that rejects ``on_llm_start`` stops the
model call before any request is sent.

Hook events dispatched here:

- ``on_llm_start`` / ``on_llm_end`` for chat models and LLMs
- ``on_tool_call`` / ``on_tool_result`` for LangChain tools
- ``on_node_enter`` / ``on_node_exit`` for LangGraph nodes

LangChain callbacks cannot replace the data they observe. A hook that
returns ``HookResult.modify(...)`` here therefore stops the run instead of
letting the unmodified data through.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastagentic.hooks.dispatch import (
    FRAMEWORK_EVENTS,
    HookRejectedError,
    app_hooks,
    dispatch_hook,
    has_hooks,
    hook_context_for,
)

_EVENTS = FRAMEWORK_EVENTS | {"on_tool_call", "on_tool_result"}


def _message_to_dict(message: Any) -> dict[str, Any]:
    role = getattr(message, "type", None) or getattr(message, "role", "user")
    return {"role": role, "content": getattr(message, "content", str(message))}


def hook_callbacks(agent_ctx: Any) -> list[Any]:
    """Return LangChain callback handlers that dispatch the app's hooks.

    Returns an empty list when no relevant hook is registered or when
    ``langchain_core`` is not installed.
    """
    hooks = app_hooks(agent_ctx)
    if not any(has_hooks(event, hooks) for event in _EVENTS):
        return []
    try:
        from langchain_core.callbacks import AsyncCallbackHandler
    except ImportError:  # pragma: no cover - adapter needs langchain_core anyway
        return []

    class FastAgenticHookHandler(AsyncCallbackHandler):
        """Run FastAgentic hooks at LangChain callback points."""

        raise_error = True
        run_inline = True

        def __init__(self) -> None:
            super().__init__()
            self._nodes: dict[UUID, str] = {}
            self._tools: dict[UUID, str] = {}

        async def _gate(self, event: str, **fields: Any) -> None:
            if not has_hooks(event, hooks):
                return
            hctx = hook_context_for(agent_ctx, **fields)
            before = {k: getattr(hctx, k) for k in fields}
            await dispatch_hook(event, hctx, hooks)
            for key, value in before.items():
                if getattr(hctx, key) is not value:
                    raise HookRejectedError(
                        event,
                        "A hook modified data that LangChain callbacks cannot replace; "
                        "stopping instead of passing the unmodified data on",
                    )

        async def on_chat_model_start(
            self,
            serialized: dict[str, Any],
            messages: list[list[Any]],
            **kwargs: Any,
        ) -> None:
            flat = [_message_to_dict(m) for batch in messages for m in batch]
            model = (kwargs.get("metadata") or {}).get("ls_model_name") or (
                (serialized or {}).get("name")
            )
            await self._gate("on_llm_start", messages=flat, model=model)

        async def on_llm_start(
            self,
            serialized: dict[str, Any],
            prompts: list[str],
            **kwargs: Any,
        ) -> None:
            flat = [{"role": "user", "content": p} for p in prompts]
            model = (kwargs.get("metadata") or {}).get("ls_model_name") or (
                (serialized or {}).get("name")
            )
            await self._gate("on_llm_start", messages=flat, model=model)

        async def on_llm_end(self, response: Any, **kwargs: Any) -> None:
            texts = [
                getattr(g, "text", str(g))
                for gens in getattr(response, "generations", [])
                for g in gens
            ]
            await self._gate("on_llm_end", response="\n".join(texts))

        async def on_tool_start(
            self,
            serialized: dict[str, Any],
            input_str: str,
            *,
            run_id: UUID,
            inputs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
            self._tools[run_id] = name
            await self._gate(
                "on_tool_call",
                tool_name=name,
                tool_input=inputs if inputs is not None else input_str,
            )

        async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
            name = self._tools.pop(run_id, None)
            await self._gate("on_tool_result", tool_name=name, tool_output=output)

        async def on_chain_start(
            self,
            serialized: dict[str, Any],
            inputs: dict[str, Any],
            *,
            run_id: UUID,
            metadata: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            node = (metadata or {}).get("langgraph_node")
            if node is None or kwargs.get("name") != node:
                return
            self._nodes[run_id] = node
            await self._gate("on_node_enter", node_name=node, node_input=inputs)

        async def on_chain_end(
            self, outputs: dict[str, Any], *, run_id: UUID, **kwargs: Any
        ) -> None:
            node = self._nodes.pop(run_id, None)
            if node is None:
                return
            await self._gate("on_node_exit", node_name=node, node_output=outputs)

    return [FastAgenticHookHandler()]
