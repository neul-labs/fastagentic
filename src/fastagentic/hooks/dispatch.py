"""Hook dispatch for FastAgentic.

This module runs registered hooks for a lifecycle event and enforces the
:class:`~fastagentic.hooks.base.HookResult` they return:

- ``REJECT`` raises :class:`HookRejectedError`, which stops the action.
- ``MODIFY`` replaces the data the event carries (for example the tool
  input for ``on_tool_call`` or the LLM messages for ``on_llm_start``).
- ``SKIP`` stops running further hooks. For events that run before an
  action (``on_request``, ``on_llm_start``, ``on_tool_call`` and
  ``on_node_enter``) the action is not performed, so SKIP is enforced
  like REJECT.

A hook that raises an exception stops the action too. Hooks fail closed:
an error in a guardrail hook never lets the action through.

Hooks come from two places: :class:`~fastagentic.hooks.base.Hook`
instances (passed to ``App(hooks=[...])`` or ``App.add_hook``) and
functions registered with the ``@hook("event")`` decorator.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import structlog

from fastagentic.hooks.base import (
    Hook,
    HookContext,
    HookResult,
    HookResultAction,
    get_registered_hooks,
)

if TYPE_CHECKING:
    from fastagentic.context import AgentContext

logger = structlog.get_logger()

#: Events FastAgentic dispatches itself, wherever the action happens.
#: ``on_request``, ``on_response`` and ``on_error`` run around every agent
#: endpoint. ``on_tool_call`` and ``on_tool_result`` run around every tool
#: call made through ``App.call_tool`` and the MCP HTTP and stdio servers.
#: ``on_checkpoint`` and ``on_resume`` run in the adapter checkpoint path.
CORE_EVENTS: frozenset[str] = frozenset(
    {
        "on_request",
        "on_response",
        "on_error",
        "on_tool_call",
        "on_tool_result",
        "on_checkpoint",
        "on_resume",
    }
)

#: Events that need a hook point inside the agent framework. FastAgentic
#: dispatches them for the LangChain and LangGraph adapters (through a
#: LangChain callback handler) and through :func:`dispatch_llm_call` for
#: custom code. Other adapters do not dispatch them yet; registering one of
#: these hooks on an endpoint served by such an adapter warns loudly.
FRAMEWORK_EVENTS: frozenset[str] = frozenset(
    {"on_llm_start", "on_llm_end", "on_node_enter", "on_node_exit"}
)

#: Events that are documented but not dispatched anywhere yet. Registering a
#: hook for one of these warns loudly, so it never fails open in silence.
UNDISPATCHED_EVENTS: frozenset[str] = frozenset(
    {
        "on_retry",
        "on_memory_add",
        "on_memory_search",
        "on_agent_start",
        "on_agent_end",
        "on_task_start",
        "on_task_end",
    }
)

LIFECYCLE_EVENTS: frozenset[str] = frozenset({"on_startup", "on_shutdown"})

ALL_EVENTS: frozenset[str] = CORE_EVENTS | FRAMEWORK_EVENTS | UNDISPATCHED_EVENTS

# Which HookContext field a MODIFY result replaces, per event.
_MODIFY_FIELD: dict[str, str] = {
    "on_request": "request",
    "on_response": "response",
    "on_llm_start": "messages",
    "on_llm_end": "response",
    "on_tool_call": "tool_input",
    "on_tool_result": "tool_output",
    "on_node_enter": "node_input",
    "on_node_exit": "node_output",
}


# Events that run before an action. SKIP on these means the action is not
# performed, so it is enforced like REJECT.
_GATE_EVENTS: frozenset[str] = frozenset(
    {"on_request", "on_llm_start", "on_tool_call", "on_node_enter"}
)


class HookRejectedError(Exception):
    """Raised when a hook rejects an action with ``HookResult.reject``.

    Attributes:
        event: The hook event that rejected, for example ``"on_tool_call"``.
        reason: The message the hook gave.
    """

    def __init__(self, event: str, reason: str | None = None) -> None:
        self.event = event
        self.reason = reason or "Rejected by hook"
        super().__init__(f"{event}: {self.reason}")


def overridden_events(hook_obj: Any) -> set[str]:
    """Return the hook events a Hook instance actually implements.

    For :class:`Hook` subclasses, only methods that override the base class
    count. For other objects, any ``on_*`` coroutine method counts.
    """
    events: set[str] = set()
    for event in ALL_EVENTS:
        method = getattr(hook_obj, event, None)
        if method is None or not callable(method):
            continue
        if isinstance(hook_obj, Hook):
            base_method = getattr(Hook, event, None)
            if getattr(type(hook_obj), event, None) is base_method:
                continue
        events.add(event)
    return events


def warn_undispatched(events: Iterable[str], source: str) -> None:
    """Warn loudly about hook events that FastAgentic never dispatches.

    Covers documented events that have no dispatch point yet and event
    names FastAgentic does not know (custom events, which only run if your
    own code calls :func:`dispatch_hook`).
    """
    events = set(events) - LIFECYCLE_EVENTS
    missing = sorted((events & UNDISPATCHED_EVENTS) | (events - ALL_EVENTS))
    if not missing:
        return
    message = (
        f"{source} registers hook(s) {', '.join(missing)} that FastAgentic does not "
        "dispatch. They will not run unless your own code calls dispatch_hook() for "
        "them, so any guardrail in them will not apply."
    )
    logger.warning("hooks_not_dispatched", source=source, events=missing)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _iter_callables(event: str, hooks: Sequence[Any]) -> list[Any]:
    callables: list[Any] = []
    for hook_obj in hooks:
        if event in overridden_events(hook_obj):
            callables.append(getattr(hook_obj, event))
    callables.extend(get_registered_hooks(event))
    return callables


def has_hooks(event: str, hooks: Sequence[Any] = ()) -> bool:
    """Return True if any hook would run for ``event``."""
    return bool(_iter_callables(event, hooks))


async def dispatch_hook(
    event: str,
    ctx: HookContext,
    hooks: Sequence[Any] = (),
) -> HookResult:
    """Run every hook registered for ``event`` and enforce its result.

    Args:
        event: The hook event name, for example ``"on_tool_call"``.
        ctx: The hook context. ``MODIFY`` results are written back into it.
        hooks: Hook instances to run, in order. Functions registered with
            ``@hook(event)`` run after them.

    Returns:
        ``HookResult.proceed()`` if every hook let the action continue,
        a ``SKIP`` result if a hook asked to skip it.

    Raises:
        HookRejectedError: A hook returned ``HookResult.reject(...)``.
        Exception: A hook raised. The action must not proceed.
    """
    for func in _iter_callables(event, hooks):
        try:
            result = func(ctx)
            if inspect.isawaitable(result):
                result = await result
        except HookRejectedError:
            raise
        except Exception:
            logger.exception("hook_failed", hook_event=event, run_id=ctx.run_id)
            raise

        if result is None:
            continue
        if not isinstance(result, HookResult):
            continue

        if result.action == HookResultAction.REJECT:
            logger.warning(
                "hook_rejected",
                hook_event=event,
                run_id=ctx.run_id,
                reason=result.message,
            )
            raise HookRejectedError(event, result.message)
        if result.action == HookResultAction.MODIFY:
            field_name = _MODIFY_FIELD.get(event)
            if field_name is not None:
                setattr(ctx, field_name, result.data)
            else:
                ctx.metadata["hook_data"] = result.data
        elif result.action == HookResultAction.SKIP:
            if event in _GATE_EVENTS:
                # Skipping a gated action means it does not happen.
                raise HookRejectedError(event, result.message or "Skipped by hook")
            return result

    return HookResult.proceed()


def hook_context_for(
    agent_ctx: AgentContext | None,
    *,
    run_id: str | None = None,
    endpoint: str = "",
    **fields: Any,
) -> HookContext:
    """Build a HookContext, from an AgentContext when one is available."""
    if agent_ctx is not None:
        ctx = HookContext.from_agent_context(agent_ctx)
    else:
        ctx = HookContext(run_id=run_id or "", endpoint=endpoint)
    for key, value in fields.items():
        setattr(ctx, key, value)
    return ctx


def app_hooks(agent_ctx: Any) -> list[Any]:
    """Return the Hook instances registered on the App behind a context."""
    app = getattr(agent_ctx, "app", None)
    return list(getattr(app, "hooks", None) or [])


async def dispatch_llm_call(
    agent_ctx: AgentContext | None,
    call: Any,
    *,
    messages: list[dict[str, Any]] | None = None,
    model: str | None = None,
    hooks: Sequence[Any] | None = None,
) -> Any:
    """Run an LLM call between the ``on_llm_start`` and ``on_llm_end`` hooks.

    Use this in custom agents and adapters that make LLM calls themselves.
    ``call`` receives the (possibly modified) messages and returns the
    response. A rejecting ``on_llm_start`` hook stops the call before it is
    made; a rejecting ``on_llm_end`` hook stops the response from being
    returned.

    Example:
        response = await dispatch_llm_call(
            ctx,
            lambda msgs: client.chat(model="m", messages=msgs),
            messages=[{"role": "user", "content": "hi"}],
            model="m",
        )
    """
    hook_list = list(hooks) if hooks is not None else app_hooks(agent_ctx)
    hctx = hook_context_for(agent_ctx, messages=list(messages or []), model=model)
    await dispatch_hook("on_llm_start", hctx, hook_list)

    response = call(hctx.messages)
    if inspect.isawaitable(response):
        response = await response

    hctx.response = response
    await dispatch_hook("on_llm_end", hctx, hook_list)
    return hctx.response
