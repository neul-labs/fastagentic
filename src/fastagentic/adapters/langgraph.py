"""LangGraph adapter for FastAgentic.

This adapter wraps LangGraph StateGraphs to expose them via FastAgentic endpoints
with node-level checkpointing and streaming.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from fastagentic.adapters._langchain_hooks import hook_callbacks
from fastagentic.adapters.base import AdapterContext, BaseAdapter
from fastagentic.types import StreamEvent, StreamEventType

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


def _extract_message_text(content: Any) -> str:
    """Extract plain text from a LangChain message chunk's content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_type = block.get("type")
                text = block.get("text")
                if block_type in (None, "text") and isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


class LangGraphAdapter(BaseAdapter):
    """Adapter for LangGraph StateGraphs.

    Wraps a compiled LangGraph to work with FastAgentic's endpoint system,
    providing node-level streaming, checkpointing, and conditional routing.

    Example:
        from langgraph.graph import StateGraph
        from fastagentic.adapters.langgraph import LangGraphAdapter

        workflow = StateGraph(MyState)
        workflow.add_node("process", process_node)
        workflow.add_node("validate", validate_node)
        graph = workflow.compile()

        adapter = LangGraphAdapter(graph)

        @agent_endpoint(path="/workflow", runnable=adapter, durable=True)
        async def run_workflow(input: WorkflowInput) -> WorkflowOutput:
            ...
    """

    #: on_llm_*, on_node_* and tool hooks run through a LangChain callback handler.
    dispatches_framework_hooks = True

    def __init__(
        self,
        graph: CompiledStateGraph,
        *,
        checkpoint_nodes: list[str] | None = None,
        stream_mode: str | list[str] = "values",
    ) -> None:
        """Initialize the LangGraph adapter.

        Args:
            graph: A compiled LangGraph StateGraph
            checkpoint_nodes: Nodes after which to create checkpoints (None = all)
            stream_mode: Streaming mode - "values", "updates", "messages", "debug",
                or a list of modes (e.g. ["messages", "updates"])
        """
        self.graph = graph
        self.checkpoint_nodes = checkpoint_nodes
        self.stream_mode = stream_mode

    async def invoke(self, input: Any, ctx: AdapterContext | Any) -> Any:
        """Run the LangGraph and return the final state.

        Args:
            input: The initial state or input dict
            ctx: The adapter context

        Returns:
            The final graph state
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        # Convert Pydantic models to dict
        if hasattr(input, "model_dump"):
            input = input.model_dump()

        # Check for resume from checkpoint
        checkpoint = await self.on_resume(adapter_ctx)
        if checkpoint:
            input = {**input, **checkpoint.get("state", {})}
            adapter_ctx.agent_ctx.run.mark_resumed()

        # Build config with run metadata
        config = {
            "configurable": {
                "thread_id": adapter_ctx.run_id,
            },
            "metadata": {
                "run_id": adapter_ctx.run_id,
                **adapter_ctx.metadata,
            },
            "callbacks": hook_callbacks(adapter_ctx.agent_ctx),
        }

        # Run the graph
        result = await self.graph.ainvoke(input, config=config)

        return result

    async def stream(self, input: Any, ctx: AdapterContext | Any) -> AsyncIterator[StreamEvent]:
        """Stream events from the LangGraph execution.

        Yields node-level events including state updates and checkpoints.

        Args:
            input: The initial state or input dict
            ctx: The adapter context

        Yields:
            StreamEvent objects for nodes, state updates, etc.
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        # Convert Pydantic models to dict
        if hasattr(input, "model_dump"):
            input = input.model_dump()

        # Check for resume from checkpoint
        checkpoint = await self.on_resume(adapter_ctx)
        if checkpoint:
            input = {**input, **checkpoint.get("state", {})}
            adapter_ctx.agent_ctx.run.mark_resumed()
            yield StreamEvent(
                type=StreamEventType.NODE_START,
                data={"name": "__resume__", "checkpoint": checkpoint},
                run_id=adapter_ctx.run_id,
            )

        async for event in self._stream_graph(input, adapter_ctx):
            yield event

    async def _stream_graph(
        self, input: Any, adapter_ctx: AdapterContext
    ) -> AsyncIterator[StreamEvent]:
        """Run the graph on already-merged input, without loading a checkpoint."""
        config = {
            "configurable": {
                "thread_id": adapter_ctx.run_id,
            },
            "metadata": {
                "run_id": adapter_ctx.run_id,
                **adapter_ctx.metadata,
            },
            "callbacks": hook_callbacks(adapter_ctx.agent_ctx),
        }

        try:
            current_node: str | None = None
            final_state: dict[str, Any] = {}
            collected_text: list[str] = []
            is_multi_mode = isinstance(self.stream_mode, list)

            async for raw_event in self.graph.astream(
                input,
                config=config,
                stream_mode=self.stream_mode,
            ):
                if is_multi_mode:
                    if not (isinstance(raw_event, tuple) and len(raw_event) == 2):
                        continue
                    mode, event = raw_event
                else:
                    mode, event = self.stream_mode, raw_event

                if mode == "values":
                    # Values mode: event is the current state
                    final_state = event if isinstance(event, dict) else {}
                    yield StreamEvent(
                        type=StreamEventType.TOKEN,
                        data={"state": final_state},
                        run_id=adapter_ctx.run_id,
                    )

                elif mode == "updates":
                    # Updates mode: event is {node_name: updates}
                    if isinstance(event, dict):
                        for node_name, updates in event.items():
                            if node_name == "__interrupt__":
                                interrupts = []
                                for intr in updates:
                                    item = {"value": intr.value}
                                    if getattr(intr, "id", None) is not None:
                                        item["id"] = intr.id
                                    interrupts.append(item)
                                yield StreamEvent(
                                    type=StreamEventType.MESSAGE,
                                    data={"interrupt": interrupts},
                                    run_id=adapter_ctx.run_id,
                                )
                                continue

                            # Node start
                            if node_name != current_node:
                                if current_node:
                                    yield StreamEvent(
                                        type=StreamEventType.NODE_END,
                                        data={"name": current_node},
                                        run_id=adapter_ctx.run_id,
                                    )
                                current_node = node_name
                                yield StreamEvent(
                                    type=StreamEventType.NODE_START,
                                    data={"name": node_name},
                                    run_id=adapter_ctx.run_id,
                                )

                            # State update
                            yield StreamEvent(
                                type=StreamEventType.TOKEN,
                                data={"node": node_name, "updates": updates},
                                run_id=adapter_ctx.run_id,
                            )

                            # Checkpoint if configured
                            if isinstance(updates, dict) and self._should_checkpoint(node_name):
                                checkpoint = {"node": node_name, "state": updates}
                                await self.on_checkpoint(checkpoint, adapter_ctx)
                                yield StreamEvent(
                                    type=StreamEventType.CHECKPOINT,
                                    data={
                                        "node": node_name,
                                        "checkpoint_id": checkpoint.get("checkpoint_id"),
                                    },
                                    run_id=adapter_ctx.run_id,
                                )

                            if isinstance(updates, dict):
                                final_state = {**final_state, **updates}

                elif mode == "messages":
                    # Messages mode: event is (message_chunk, metadata)
                    if not (isinstance(event, tuple) and len(event) == 2):
                        continue
                    chunk, metadata = event
                    node_name = (
                        metadata.get("langgraph_node") if isinstance(metadata, dict) else None
                    )

                    if node_name and node_name != current_node:
                        if current_node:
                            yield StreamEvent(
                                type=StreamEventType.NODE_END,
                                data={"name": current_node},
                                run_id=adapter_ctx.run_id,
                            )
                        current_node = node_name
                        yield StreamEvent(
                            type=StreamEventType.NODE_START,
                            data={"name": node_name},
                            run_id=adapter_ctx.run_id,
                        )

                    text = _extract_message_text(getattr(chunk, "content", ""))
                    if text:
                        collected_text.append(text)
                        yield StreamEvent(
                            type=StreamEventType.TOKEN,
                            data={"content": text, "node": node_name},
                            run_id=adapter_ctx.run_id,
                        )

                    tool_call_chunks = getattr(chunk, "tool_call_chunks", None)
                    if tool_call_chunks:
                        for tc in tool_call_chunks:
                            if isinstance(tc, dict):
                                yield StreamEvent(
                                    type=StreamEventType.TOOL_CALL,
                                    data={
                                        "name": tc.get("name"),
                                        "args": tc.get("args"),
                                        "id": tc.get("id"),
                                        "node": node_name,
                                    },
                                    run_id=adapter_ctx.run_id,
                                )

                elif mode == "debug":
                    # Debug mode: detailed execution events
                    yield StreamEvent(
                        type=StreamEventType.TOKEN,
                        data={"debug": event},
                        run_id=adapter_ctx.run_id,
                    )

            # Close last node
            if current_node:
                yield StreamEvent(
                    type=StreamEventType.NODE_END,
                    data={"name": current_node},
                    run_id=adapter_ctx.run_id,
                )

            # Done
            if not final_state and collected_text:
                final_state = {"content": "".join(collected_text)}
            yield StreamEvent(
                type=StreamEventType.DONE,
                data={"result": final_state},
                run_id=adapter_ctx.run_id,
            )

        except Exception as e:
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"error": str(e), "node": current_node},
                run_id=adapter_ctx.run_id,
            )

    async def stream_events(
        self, input: Any, ctx: AdapterContext | Any
    ) -> AsyncIterator[StreamEvent]:
        """Stream detailed events including LLM tokens and tool calls.

        Uses LangGraph's astream_events for maximum detail.

        Args:
            input: The initial state
            ctx: The adapter context

        Yields:
            Detailed StreamEvent objects
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        if hasattr(input, "model_dump"):
            input = input.model_dump()

        config = {
            "configurable": {
                "thread_id": adapter_ctx.run_id,
            },
            "callbacks": hook_callbacks(adapter_ctx.agent_ctx),
        }

        # Keep v2 run IDs local to this stream. A nested RunnableLambda can
        # inherit both the node name and the checkpoint namespace.
        active_nodes: dict[str, tuple[str, str]] = {}
        try:
            async for event in self.graph.astream_events(input, config=config, version="v2"):
                stream_event = self._convert_event(event, adapter_ctx.run_id)
                if stream_event is None:
                    continue

                if stream_event.type in (StreamEventType.NODE_START, StreamEventType.NODE_END):
                    namespace = event["metadata"].get("langgraph_checkpoint_ns")
                    chain_id = event.get("run_id")
                    if namespace and chain_id:
                        key = (namespace, event["name"])
                        parents = event.get("parent_ids") or ()
                        if any(active_nodes.get(parent) == key for parent in parents):
                            continue
                        if stream_event.type == StreamEventType.NODE_START:
                            active_nodes[chain_id] = key
                        else:
                            active_nodes.pop(chain_id, None)

                yield stream_event

            yield StreamEvent(
                type=StreamEventType.DONE,
                data={},
                run_id=adapter_ctx.run_id,
            )

        except Exception as e:
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"error": str(e)},
                run_id=adapter_ctx.run_id,
            )

    def _convert_event(self, event: dict[str, Any], run_id: str) -> StreamEvent | None:
        """Convert a LangGraph event to a FastAgentic StreamEvent."""
        event_type = event.get("event", "")
        data = event.get("data", {})
        name = event.get("name", "")
        node = (event.get("metadata") or {}).get("langgraph_node")

        # Conditional entry points can emit chain events for the START sentinel.
        if event_type in ("on_chain_start", "on_chain_end") and (
            not node or node in ("__start__", "__end__") or name != node
        ):
            return None

        if event_type == "on_chain_start":
            return StreamEvent(
                type=StreamEventType.NODE_START,
                data={"name": name},
                run_id=run_id,
            )

        elif event_type == "on_chain_end":
            return StreamEvent(
                type=StreamEventType.NODE_END,
                data={"name": name, "output": data.get("output")},
                run_id=run_id,
            )

        elif event_type == "on_chat_model_stream":
            chunk = data.get("chunk")
            if chunk:
                content = getattr(chunk, "content", "")
                if content:
                    return StreamEvent(
                        type=StreamEventType.TOKEN,
                        data={"content": content, "node": node},
                        run_id=run_id,
                    )

        elif event_type == "on_tool_start":
            return StreamEvent(
                type=StreamEventType.TOOL_CALL,
                data={"name": name, "input": data.get("input"), "node": node},
                run_id=run_id,
            )

        elif event_type == "on_tool_end":
            return StreamEvent(
                type=StreamEventType.TOOL_RESULT,
                data={"name": name, "output": data.get("output"), "node": node},
                run_id=run_id,
            )

        return None

    def _should_checkpoint(self, node_name: str) -> bool:
        """Check if a checkpoint should be created after this node."""
        if self.checkpoint_nodes is None:
            return True  # Checkpoint all nodes
        return node_name in self.checkpoint_nodes

    async def resume_from(
        self,
        checkpoint_id: str,
        input: Any,
        ctx: AdapterContext | Any,
    ) -> AsyncIterator[StreamEvent]:
        """Resume execution from a specific checkpoint.

        Args:
            checkpoint_id: The checkpoint to resume from
            input: Additional input to merge with checkpoint state
            ctx: The adapter context

        Yields:
            StreamEvent objects from resumed execution
        """
        adapter_ctx = self._ensure_adapter_context(ctx)

        # Try to load checkpoint from the run's checkpoints
        checkpoints = adapter_ctx.agent_ctx.run.checkpoints
        checkpoint = None
        for cp in checkpoints:
            if cp.get("checkpoint_id") == checkpoint_id:
                checkpoint = cp
                break

        if not checkpoint:
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"error": f"Checkpoint {checkpoint_id} not found"},
                run_id=adapter_ctx.run_id,
            )
            return

        # Merge checkpoint state with new input
        if hasattr(input, "model_dump"):
            input = input.model_dump()

        merged_state = {**checkpoint.get("state", {}), **input}

        await self._dispatch_resume_hooks(checkpoint, adapter_ctx)
        adapter_ctx.agent_ctx.run.mark_resumed()
        yield StreamEvent(
            type=StreamEventType.NODE_START,
            data={"name": "__resume__", "checkpoint": checkpoint},
            run_id=adapter_ctx.run_id,
        )

        # Not stream(): it would reload the latest checkpoint over merged_state
        async for event in self._stream_graph(merged_state, adapter_ctx):
            yield event

    def with_checkpoints(self, nodes: list[str]) -> LangGraphAdapter:
        """Create a new adapter with specific checkpoint nodes.

        Args:
            nodes: List of node names to checkpoint after

        Returns:
            A new LangGraphAdapter with the specified checkpoint nodes
        """
        return LangGraphAdapter(
            self.graph,
            checkpoint_nodes=nodes,
            stream_mode=self.stream_mode,
        )

    def with_stream_mode(self, mode: str | list[str]) -> LangGraphAdapter:
        """Create a new adapter with a different stream mode.

        Args:
            mode: Stream mode ("values", "updates", "messages", "debug", or a list of modes)

        Returns:
            A new LangGraphAdapter with the specified stream mode
        """
        return LangGraphAdapter(
            self.graph,
            checkpoint_nodes=self.checkpoint_nodes,
            stream_mode=mode,
        )
