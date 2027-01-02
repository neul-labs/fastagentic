# LangGraph Adapter

The LangGraph adapter wraps [LangGraph](https://langchain-ai.github.io/langgraph/) state graphs for deployment through FastAgentic. Deploy complex stateful workflows with full durability and streaming.

## TL;DR

Wrap any compiled LangGraph `StateGraph` and get REST + MCP + node-level streaming + checkpoint durability.

## Before FastAgentic

```python
from fastapi import FastAPI, Depends
from fastapi.security import HTTPBearer
from sse_starlette import EventSourceResponse
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import json

app = FastAPI()
security = HTTPBearer()

# Define graph
class AgentState(TypedDict):
    messages: list
    next_step: str

workflow = StateGraph(AgentState)
workflow.add_node("research", research_node)
workflow.add_node("write", write_node)
workflow.add_edge("research", "write")
workflow.add_edge("write", END)
workflow.set_entry_point("research")

checkpointer = MemorySaver()  # Not durable!
graph = workflow.compile(checkpointer=checkpointer)

@app.post("/workflow")
async def run_workflow(input: dict, user = Depends(verify_token)):
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = await graph.ainvoke(input, config)
    return result

@app.post("/workflow/stream")
async def stream_workflow(input: dict, user = Depends(verify_token)):
    async def generate():
        config = {"configurable": {"thread_id": str(uuid4())}}
        async for event in graph.astream_events(input, config, version="v2"):
            yield {"event": event["event"], "data": json.dumps(event["data"])}
    return EventSourceResponse(generate())

# Missing: durable checkpoints, resume, MCP, auth, cost tracking, etc.
```

## After FastAgentic

```python
from fastagentic import App, agent_endpoint
from fastagentic.adapters.langgraph import LangGraphAdapter
from langgraph.graph import StateGraph, END
from typing import TypedDict

class AgentState(TypedDict):
    messages: list
    next_step: str

workflow = StateGraph(AgentState)
workflow.add_node("research", research_node)
workflow.add_node("write", write_node)
workflow.add_edge("research", "write")
workflow.add_edge("write", END)
workflow.set_entry_point("research")

graph = workflow.compile()

app = App(
    title="Research Workflow",
    oidc_issuer="https://auth.company.com",
    durable_store="postgres://...",
)

@agent_endpoint(
    path="/workflow",
    runnable=LangGraphAdapter(graph),
    input_model=WorkflowInput,
    output_model=WorkflowOutput,
    stream=True,
    durable=True,
)
async def run_workflow(input: WorkflowInput) -> WorkflowOutput:
    pass
```

## What You Get

### Automatic Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `POST /workflow` | Run graph synchronously |
| `POST /workflow/stream` | Run with node-level streaming |
| `GET /workflow/{run_id}` | Get run status and result |
| `GET /workflow/{run_id}/events` | Replay event stream |
| `POST /workflow/{run_id}/resume` | Resume from checkpoint |
| `GET /workflow/{run_id}/state` | Get current graph state |

### LangGraph-Specific Features

**Node-Level Streaming**

`LangGraphAdapter.stream_events()` matches chain names to `metadata.langgraph_node`
and skips the internal `__start__` and `__end__` markers. When LangGraph supplies
v2 ancestry and checkpoint namespaces, a nested runnable named after its parent
node produces no extra node events. Parallel calls and nodes in subgraphs keep
their own events. Token and tool events carry the source node in `data["node"]`,
or `None` if LangGraph omits it.

```
node_start: {name: "research"}
token: {content: "Researching...", node: "research"}
tool_call: {name: "search", input: {...}, node: "research"}
tool_result: {name: "search", output: [...], node: "research"}
node_end: {name: "research", output: {...}}
node_start: {name: "write"}
...
```

**State Checkpointing**

In `stream_mode="updates"`, `stream()` emits a `checkpoint` event with
`{"node": node_name, "checkpoint_id": checkpoint_id}` for each node selected by
`checkpoint_nodes` (all by default). Pass that ID to `resume_from()` with the same
context, which holds the run's checkpoints:

```python
from fastagentic.types import StreamEventType

adapter = LangGraphAdapter(graph, stream_mode="updates")

checkpoint_id = None
async for event in adapter.stream(input, ctx):
    if event.type == StreamEventType.CHECKPOINT and checkpoint_id is None:
        checkpoint_id = event.data["checkpoint_id"]  # first checkpoint

if checkpoint_id:
    async for event in adapter.resume_from(checkpoint_id, {"x": "new"}, ctx):
        print(event.type, event.data)
```

The graph receives the checkpoint's saved node updates merged with the new input;
new values win. Updates from other nodes are not included.
Use `stream_events()` for detailed model and tool events.

```bash
# Resume from last checkpoint after failure
curl -X POST /workflow/run-123/resume

# Or resume from specific checkpoint
curl -X POST /workflow/run-123/resume?checkpoint=chk-456
```

**Human-in-the-Loop**

Use LangGraph interrupts with FastAgentic:

```python
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools))
workflow.add_node("human", human_approval_node)

# Interrupt before human node
graph = workflow.compile(checkpointer=checkpointer, interrupt_before=["human"])
```

Use LangGraph's checkpoint and resume facilities to handle the pause.
`stream_events()` does not emit an `interrupt` event.

**Conditional Branching**

```python
def route(state):
    if state["needs_review"]:
        return "review"
    return "publish"

workflow.add_conditional_edges("analyze", route, {
    "review": "human_review",
    "publish": "auto_publish"
})
```

When `route` selects the review branch, `stream_events()` shows the transition
through the two graph nodes. The routing function receives no node events.

```
node_end: {name: "analyze", output: {needs_review: true}}
node_start: {name: "human_review"}
```

## Configuration Options

### LangGraphAdapter Constructor

```python
adapter = LangGraphAdapter(graph, stream_mode="updates", checkpoint_nodes=["research"])
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `graph` | required | Compiled LangGraph |
| `checkpoint_nodes` | `None` | Nodes to checkpoint in updates mode. Defaults to all nodes. |
| `stream_mode` | `"values"` | Controls `stream()`. Choose `"values"`, `"updates"` or `"debug"`. |

## Events from `stream_events()`

| Event | Description | Payload |
|-------|-------------|---------|
| `node_start` | Node begins | `{name}` |
| `node_end` | Node completes | `{name, output}` |
| `token` | LLM output | `{content, node}` |
| `tool_call` | Tool invoked | `{name, input, node}` |
| `tool_result` | Tool returns | `{name, output, node}` |
| `done` | Stream completed | `{}` |
| `error` | Stream failed | `{error}` |

## Stream Modes

Pass `stream_mode` to `LangGraphAdapter(...)` or `.with_stream_mode(...)`:

| Mode | Description |
|------|-------------|
| `"values"` | Emits full graph state after each step (default). |
| `"updates"` | Emits per-node state updates with `node_start`, `node_end`, and `checkpoint` events. |
| `"messages"` | Streams LLM message chunks as `token` events (`{content, node}`), emits `node_start`/`node_end` when `metadata["langgraph_node"]` changes, and maps `tool_call_chunks` to `tool_call` events. |
| `"debug"` | Emits raw LangGraph debug events. |
| `list[str]` (e.g., `["messages", "updates"]`) | Combines multiple LangGraph stream modes in one stream—for example, token streaming and checkpoints together. |

## Checkpoint State

The adapter persists:
- Full graph state at each node
- Node execution history
- Tool call results
- Token and cost counters
- Interrupt status

## Migration Guide

### From LangGraph with MemorySaver

Replace:
```python
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
graph = workflow.compile(checkpointer=checkpointer)
```

With:
```python
# No checkpointer needed - FastAgentic handles it
graph = workflow.compile()
adapter = LangGraphAdapter(graph)
```

### From LangGraph with PostgresSaver

Replace:
```python
from langgraph.checkpoint.postgres import PostgresSaver
checkpointer = PostgresSaver.from_conn_string(conn_string)
graph = workflow.compile(checkpointer=checkpointer)
```

With:
```python
# FastAgentic manages the connection
graph = workflow.compile()
app = App(..., durable_store="postgres://...")

@agent_endpoint(path="/workflow", runnable=LangGraphAdapter(graph), durable=True)
```

## Common Patterns

### Multi-Step Research

```python
class ResearchState(TypedDict):
    query: str
    sources: list[str]
    findings: list[dict]
    report: str

workflow = StateGraph(ResearchState)
workflow.add_node("search", search_node)
workflow.add_node("analyze", analyze_node)
workflow.add_node("synthesize", synthesize_node)
workflow.add_edge("search", "analyze")
workflow.add_edge("analyze", "synthesize")
workflow.add_edge("synthesize", END)

@agent_endpoint(
    path="/research",
    runnable=LangGraphAdapter(workflow.compile()),
    stream=True,
    durable=True,
)
async def research(query: str) -> ResearchReport:
    pass
```

### Approval Workflows

```python
workflow.add_node("draft", draft_node)
workflow.add_node("review", human_review_node)
workflow.add_node("publish", publish_node)

graph = workflow.compile(checkpointer=checkpointer, interrupt_before=["review"])

@agent_endpoint(
    path="/content",
    runnable=LangGraphAdapter(graph),
    durable=True,
)
async def create_content(topic: str) -> Content:
    pass
```

Usage:
```bash
# Start workflow
curl -X POST /content -d '{"topic": "AI trends"}'
# Returns: {run_id: "run-123", status: "interrupted", node: "review"}

# Approve and continue
curl -X POST /content/run-123/resume -d '{"approved": true}'
```

## Next Steps

- [Adapters Overview](index.md) - Compare adapters
- [PydanticAI Adapter](pydanticai.md) - For type-safe agents
- [Custom Adapters](custom.md) - Build your own
