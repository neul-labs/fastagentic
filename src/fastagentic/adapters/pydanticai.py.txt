"""PydanticAI adapter for FastAgentic.

This adapter wraps PydanticAI Agents to expose them via FastAgentic endpoints
with full streaming support and Logfire integration.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

from fastagentic.adapters.base import AdapterContext, BaseAdapter
from fastagentic.types import StreamEvent, StreamEventType

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pydantic_ai import Agent


class PydanticAIAdapter(BaseAdapter):
    """Adapter for PydanticAI Agents.

    Wraps a PydanticAI Agent to work with FastAgentic's endpoint system,
    providing streaming, checkpointing, and observability.

    Example:
        from pydantic_ai import Agent
        from fastagentic.adapters.pydanticai import PydanticAIAdapter

        agent = Agent("openai:gpt-4o", output_type=MyOutput)
        adapter = PydanticAIAdapter(agent)

        @agent_endpoint(path="/analyze", runnable=adapter, stream=True)
        async def analyze(input: AnalyzeInput) -> AnalyzeOutput:
            ...
    """

    def __init__(
        self,
        agent: Agent[Any, Any],
        *,
        deps: Any = None,
        model: str | None = None,
        checkpoint_on_tool: bool = True,
    ) -> None:
        """Initialize the PydanticAI adapter.

        Args:
            agent: A PydanticAI Agent instance
            deps: Optional dependencies to pass to the agent
            model: Optional model override
            checkpoint_on_tool: Whether to create checkpoints after tool calls
        """
        self.agent = agent
        self.deps = deps
        self.model = model
        self.checkpoint_on_tool = checkpoint_on_tool

    async def invoke(self, input: Any, ctx: AdapterContext | Any) -> Any:
        """Run the PydanticAI agent and return the result.

        Args:
            input: The input to the agent (string or dict with 'message' key)
            ctx: The adapter context

        Returns:
            The agent's typed output
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        # Check for resume from checkpoint
        checkpoint = await self.on_resume(adapter_ctx)
        if checkpoint:
            adapter_ctx.state["message_history"] = self._restore_messages(
                checkpoint.get("messages", [])
            )
            adapter_ctx.agent_ctx.run.mark_resumed()

        # Extract message from input
        message = self._extract_message(input)

        # Build run kwargs
        kwargs: dict[str, Any] = {}
        if self.deps is not None:
            kwargs["deps"] = self.deps
        if self.model:
            kwargs["model"] = self.model

        # Add metadata for observability
        kwargs["message_history"] = adapter_ctx.state.get("message_history")

        # Run the agent
        result = await self.agent.run(message, **kwargs)

        self._track_usage(result, adapter_ctx)

        # Create checkpoint with final state
        messages = self._serialize_messages(result)

        await self.on_checkpoint(
            {
                "state": {"completed": True},
                "messages": messages,
                "context": {
                    "result": (
                        result.output.model_dump()
                        if hasattr(result.output, "model_dump")
                        else result.output
                    )
                },
            },
            adapter_ctx,
        )

        return result.output

    async def stream(self, input: Any, ctx: AdapterContext | Any) -> AsyncIterator[StreamEvent]:
        """Stream events from the PydanticAI agent.

        Args:
            input: The input to the agent
            ctx: The adapter context

        Yields:
            StreamEvent objects for tokens, tool calls, etc.
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        # Check for resume from checkpoint
        checkpoint = await self.on_resume(adapter_ctx)
        if checkpoint:
            adapter_ctx.state["message_history"] = self._restore_messages(
                checkpoint.get("messages", [])
            )
            adapter_ctx.agent_ctx.run.mark_resumed()
            yield StreamEvent(
                type=StreamEventType.NODE_START,
                data={"name": "__resume__", "checkpoint": checkpoint},
                run_id=adapter_ctx.run_id,
            )

        # Extract message from input
        message = self._extract_message(input)

        # Build run kwargs
        kwargs: dict[str, Any] = {}
        if self.deps is not None:
            kwargs["deps"] = self.deps
        if self.model:
            kwargs["model"] = self.model

        kwargs["message_history"] = adapter_ctx.state.get("message_history")

        try:
            async with self.agent.run_stream(message, **kwargs) as result:
                # Stream text chunks
                async for text in result.stream_text(delta=True):
                    yield StreamEvent(
                        type=StreamEventType.TOKEN,
                        data={"content": text},
                        run_id=adapter_ctx.run_id,
                    )

                # Get the final result
                final_result = await result.get_output()

                self._track_usage(result, adapter_ctx)

                # Create checkpoint with final state
                messages = self._serialize_messages(result)

                await self.on_checkpoint(
                    {
                        "state": {"completed": True},
                        "messages": messages,
                        "context": {
                            "result": (
                                final_result.model_dump()
                                if hasattr(final_result, "model_dump")
                                else final_result
                            )
                        },
                    },
                    adapter_ctx,
                )

                yield StreamEvent(
                    type=StreamEventType.CHECKPOINT,
                    data={"step": "completed"},
                    run_id=adapter_ctx.run_id,
                )

                # Yield final result
                yield StreamEvent(
                    type=StreamEventType.DONE,
                    data={
                        "result": (
                            final_result.model_dump()
                            if hasattr(final_result, "model_dump")
                            else final_result
                        )
                    },
                    run_id=adapter_ctx.run_id,
                )

        except Exception as e:
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"error": str(e)},
                run_id=adapter_ctx.run_id,
            )

    async def stream_with_tools(
        self, input: Any, ctx: AdapterContext | Any
    ) -> AsyncIterator[StreamEvent]:
        """Stream with detailed tool call events.

        This method provides more granular streaming including tool calls
        and their results.

        Args:
            input: The input to the agent
            ctx: The adapter context

        Yields:
            StreamEvent objects including tool calls
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        # Check for resume from checkpoint
        checkpoint = await self.on_resume(adapter_ctx)
        if checkpoint:
            adapter_ctx.state["message_history"] = self._restore_messages(
                checkpoint.get("messages", [])
            )
            adapter_ctx.agent_ctx.run.mark_resumed()
            yield StreamEvent(
                type=StreamEventType.NODE_START,
                data={"name": "__resume__", "checkpoint": checkpoint},
                run_id=adapter_ctx.run_id,
            )

        message = self._extract_message(input)

        kwargs: dict[str, Any] = {}
        if self.deps is not None:
            kwargs["deps"] = self.deps
        if self.model:
            kwargs["model"] = self.model

        kwargs["message_history"] = adapter_ctx.state.get("message_history")

        tool_calls: list[dict[str, Any]] = []
        final_result: Any = None
        final_run_result: Any = None

        try:
            # Lazy imports: pydantic-ai is an optional dependency, and this
            # method can only be reached with a real Agent anyway.
            from pydantic_ai.messages import (
                FunctionToolCallEvent,
                FunctionToolResultEvent,
                ModelRequest,
                ModelResponse,
                PartDeltaEvent,
                PartStartEvent,
                TextPart,
                TextPartDelta,
                UserPromptPart,
            )
            from pydantic_ai.run import AgentRunResultEvent

            # Messages accumulated so far, so a tool-complete checkpoint
            # holds restorable ModelMessage history (prompt, tool call,
            # tool return) even though the run has not finished yet. The
            # reconstructed mid-run messages lose response metadata (model
            # name, finish reason); the final checkpoint, taken from the
            # run result's all_messages(), is exact.
            accumulated_messages: list[Any] = list(adapter_ctx.state.get("message_history") or [])
            accumulated_messages.append(ModelRequest(parts=[UserPromptPart(content=message)]))
            # Buffer parallel tool calls/results so the checkpointed
            # history is one ModelResponse of calls followed by one
            # ModelRequest of returns, never dangling unanswered calls.
            pending_call_parts: list[Any] = []
            pending_result_parts: list[Any] = []
            outstanding_call_ids: set[Any] = set()

            async for event in self.agent.run_stream_events(message, **kwargs):
                if isinstance(event, FunctionToolCallEvent):
                    part = event.part
                    tool_name = getattr(part, "tool_name", "unknown")
                    try:
                        tool_input = (
                            part.args_as_dict()
                            if hasattr(part, "args_as_dict")
                            else getattr(part, "args", {})
                        )
                    except Exception:
                        tool_input = getattr(part, "args", {})
                    tool_calls.append({"name": tool_name, "input": tool_input})
                    pending_call_parts.append(part)
                    outstanding_call_ids.add(getattr(part, "tool_call_id", None))

                    yield StreamEvent(
                        type=StreamEventType.TOOL_CALL,
                        data={
                            "name": tool_name,
                            "input": tool_input,
                        },
                        run_id=adapter_ctx.run_id,
                    )

                elif isinstance(event, FunctionToolResultEvent):
                    part = event.result
                    tool_name = getattr(part, "tool_name", None) or "unknown"
                    tool_output = getattr(part, "content", None)
                    if pending_call_parts:
                        accumulated_messages.append(ModelResponse(parts=pending_call_parts))
                        pending_call_parts = []
                    pending_result_parts.append(part)
                    outstanding_call_ids.discard(getattr(part, "tool_call_id", None))

                    yield StreamEvent(
                        type=StreamEventType.TOOL_RESULT,
                        data={
                            "name": tool_name,
                            "output": tool_output,
                        },
                        run_id=adapter_ctx.run_id,
                    )

                    # Checkpoint after tool results if configured, once no
                    # tool calls are outstanding.
                    if not outstanding_call_ids:
                        accumulated_messages.append(ModelRequest(parts=pending_result_parts))
                        pending_result_parts = []
                        if self.checkpoint_on_tool:
                            await self.on_checkpoint(
                                {
                                    "state": {"step": "tool_complete", "tool_name": tool_name},
                                    "messages": self._serialize_message_list(accumulated_messages),
                                    "tool_calls": tool_calls.copy(),
                                },
                                adapter_ctx,
                            )
                            yield StreamEvent(
                                type=StreamEventType.CHECKPOINT,
                                data={"step": "tool_complete", "tool_name": tool_name},
                                run_id=adapter_ctx.run_id,
                            )

                elif isinstance(event, PartStartEvent):
                    if isinstance(event.part, TextPart) and event.part.content:
                        yield StreamEvent(
                            type=StreamEventType.TOKEN,
                            data={"content": event.part.content},
                            run_id=adapter_ctx.run_id,
                        )

                elif isinstance(event, PartDeltaEvent):
                    if isinstance(event.delta, TextPartDelta) and event.delta.content_delta:
                        yield StreamEvent(
                            type=StreamEventType.TOKEN,
                            data={"content": event.delta.content_delta},
                            run_id=adapter_ctx.run_id,
                        )

                elif isinstance(event, AgentRunResultEvent):
                    final_run_result = event.result
                    final_result = final_run_result.output

            if final_run_result is None:
                yield StreamEvent(
                    type=StreamEventType.ERROR,
                    data={"error": "Agent run ended without a final result"},
                    run_id=adapter_ctx.run_id,
                )
                return

            self._track_usage(final_run_result, adapter_ctx)

            # Final checkpoint
            await self.on_checkpoint(
                {
                    "state": {"completed": True},
                    "messages": self._serialize_messages(final_run_result),
                    "tool_calls": tool_calls,
                    "context": {
                        "result": (
                            final_result.model_dump()
                            if hasattr(final_result, "model_dump")
                            else final_result
                        )
                    },
                },
                adapter_ctx,
            )

            yield StreamEvent(
                type=StreamEventType.CHECKPOINT,
                data={"step": "completed"},
                run_id=adapter_ctx.run_id,
            )

            yield StreamEvent(
                type=StreamEventType.DONE,
                data={
                    "result": (
                        final_result.model_dump()
                        if hasattr(final_result, "model_dump")
                        else final_result
                    )
                },
                run_id=adapter_ctx.run_id,
            )

        except Exception as e:
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"error": str(e)},
                run_id=adapter_ctx.run_id,
            )

    @staticmethod
    def _track_usage(result: Any, adapter_ctx: AdapterContext) -> None:
        """Add a run result's token usage to the adapter context."""
        if not hasattr(result, "usage"):
            return
        usage = result.usage()
        # PydanticAI 1.x renamed request/response_tokens to
        # input/output_tokens; accept either spelling.
        adapter_ctx.agent_ctx.usage.input_tokens += (
            getattr(usage, "input_tokens", None) or getattr(usage, "request_tokens", 0) or 0
        )
        adapter_ctx.agent_ctx.usage.output_tokens += (
            getattr(usage, "output_tokens", None) or getattr(usage, "response_tokens", 0) or 0
        )
        adapter_ctx.agent_ctx.usage.total_tokens += usage.total_tokens or 0

    @staticmethod
    def _serialize_messages(result: Any) -> list[dict[str, Any]]:
        """Serialize a run result's messages so a checkpoint can restore them.

        Uses PydanticAI's own ``ModelMessagesTypeAdapter`` (imported lazily,
        since pydantic-ai is an optional dependency) so the checkpoint holds
        JSON-safe dicts that ``_restore_messages`` can turn back into real
        ``ModelMessage`` objects. Returns an empty list if the result has no
        messages or they cannot be serialized.
        """
        if result is None or not hasattr(result, "all_messages"):
            return []
        return PydanticAIAdapter._serialize_message_list(list(result.all_messages()))

    @staticmethod
    def _serialize_message_list(messages: list[Any]) -> list[dict[str, Any]]:
        """Serialize ModelMessage objects to JSON-safe checkpoint dicts."""
        try:
            from pydantic_ai.messages import ModelMessagesTypeAdapter

            return cast(
                "list[dict[str, Any]]",
                ModelMessagesTypeAdapter.dump_python(messages, mode="json"),
            )
        except Exception:
            logger.warning("Failed to serialize messages for checkpoint", exc_info=True)
            return []

    @staticmethod
    def _restore_messages(data: Any) -> list[Any]:
        """Restore checkpointed messages as ``ModelMessage`` objects.

        ``agent.run(message_history=...)`` expects ``ModelMessage`` objects,
        not the plain dicts stored in a checkpoint, so validate the stored
        data back through ``ModelMessagesTypeAdapter``. Checkpoints written
        before this format (role/content dicts) cannot be restored; those
        return an empty history instead of crashing the resumed run.
        """
        if not data:
            return []
        try:
            from pydantic_ai.messages import ModelMessagesTypeAdapter

            return ModelMessagesTypeAdapter.validate_python(data)
        except Exception:
            logger.warning(
                "Checkpoint messages could not be restored as ModelMessage "
                "objects; resuming without message history",
                exc_info=True,
            )
            return []

    def _extract_message(self, input: Any) -> str:
        """Extract the message string from various input formats."""
        if isinstance(input, str):
            return input

        if hasattr(input, "model_dump"):
            data = input.model_dump()
        elif isinstance(input, dict):
            data = input
        else:
            return str(input)

        # Look for common message field names
        for key in ("message", "query", "prompt", "input", "text", "content"):
            if key in data:
                return str(data[key])

        # Fallback to string representation
        return str(data)

    def with_deps(self, deps: Any) -> PydanticAIAdapter:
        """Create a new adapter with different dependencies.

        Args:
            deps: New dependencies to use

        Returns:
            A new PydanticAIAdapter with the updated deps
        """
        return PydanticAIAdapter(
            self.agent,
            deps=deps,
            model=self.model,
            checkpoint_on_tool=self.checkpoint_on_tool,
        )

    def with_model(self, model: str) -> PydanticAIAdapter:
        """Create a new adapter with a different model.

        Args:
            model: New model to use

        Returns:
            A new PydanticAIAdapter with the updated model
        """
        return PydanticAIAdapter(
            self.agent,
            deps=self.deps,
            model=model,
            checkpoint_on_tool=self.checkpoint_on_tool,
        )

    def with_checkpoints(self, on_tool: bool = True) -> PydanticAIAdapter:
        """Create a new adapter with checkpoint configuration.

        Args:
            on_tool: Whether to checkpoint after each tool call

        Returns:
            A new PydanticAIAdapter with the specified checkpoint settings
        """
        return PydanticAIAdapter(
            self.agent,
            deps=self.deps,
            model=self.model,
            checkpoint_on_tool=on_tool,
        )
