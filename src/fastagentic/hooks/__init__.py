"""Hook system for FastAgentic."""

from fastagentic.hooks.base import Hook, HookContext, HookResult, hook
from fastagentic.hooks.dispatch import HookRejectedError, dispatch_hook, dispatch_llm_call

__all__ = [
    "Hook",
    "HookContext",
    "HookRejectedError",
    "HookResult",
    "dispatch_hook",
    "dispatch_llm_call",
    "hook",
]
