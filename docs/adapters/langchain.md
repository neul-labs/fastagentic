# LangChain Adapter

The LangChain adapter wraps [LangChain](https://python.langchain.com/) runnables for deployment through FastAgentic. Deploy chains, agents, and LCEL pipelines with full governance.

## TL;DR

Wrap any LangChain `Runnable` and get REST + MCP + streaming + durability.

## Before FastAgentic

```python
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langserve import add_routes

app = FastAPI()

prompt = ChatPromptTemplate.from_template("Summarize: {text}")
llm = ChatOpenAI(model="gpt-4")
chain = prompt | llm | StrOutputParser()

add_routes(app, chain, path="/summarize")

# LangServe provides REST but:
# - No MCP protocol
# - No built-in auth
# - No durable checkpoints
# - Limited streaming control
```

## After FastAgentic

```python
from fastagentic import App, agent_endpoint
from fastagentic.adapters.langchain import LangChainAdapter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Summarize: {text}")
llm = ChatOpenAI(model="gpt-4")
chain = prompt | llm | StrOutputParser()

app = App(
    title="Summarizer",
    oidc_issuer="https://auth.company.com",
    durable_store="redis://localhost",
)

@agent_endpoint(
    path="/summarize",
    runnable=LangChainAdapter(chain),
    stream=True,
    durable=True,
    scopes=["summarize:run"],
)
async def summarize(text: str) -> str:
    pass
```

## What You Get

### Automatic Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `POST /summarize` | Run chain synchronously |
| `POST /summarize/stream` | Run with token streaming |
| `GET /summarize/{run_id}` | Get run status and result |
| `POST /summarize/{run_id}/resume` | Resume from checkpoint |

### LangChain-Specific Features

**LCEL Support**

Full support for LangChain Expression Language:

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

chain = (
    RunnableParallel(
        context=retriever,
        question=RunnablePassthrough()
    )
    | prompt
    | llm
    | parser
)

@agent_endpoint(path="/qa", runnable=LangChainAdapter(chain))
```

**Agent Executor**

Wrap LangChain agents:

```python
from langchain.agents import create_openai_functions_agent, AgentExecutor

agent = create_openai_functions_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)

@agent_endpoint(
    path="/agent",
    runnable=LangChainAdapter(executor),
    stream=True,
)
async def run_agent(query: str) -> str:
    pass
```

**Callback Integration**

LangChain callbacks work with FastAgentic events:

```python
LangChainAdapter(
    chain,
    include_callbacks=True,  # Forward callback events
)
```

## Configuration Options

### LangChainAdapter Constructor

```python
LangChainAdapter(
    runnable: Runnable,
    stream_mode: str = "values",
    checkpoint_events: list[str] | None = None,
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `runnable` | `Runnable` | required | LangChain runnable (chain, agent, LCEL pipeline) |
| `stream_mode` | `str` | `"values"` | Streaming mode: `"values"` for final outputs, `"events"` for all events |
| `checkpoint_events` | `list[str]` | `["on_chain_end", "on_tool_end"]` | Events that trigger checkpoints |

### Builder Methods

```python
# Configure checkpoint triggers
adapter = LangChainAdapter(chain).with_checkpoints(["on_chain_end", "on_tool_end"])

# Change streaming mode
adapter = LangChainAdapter(chain).with_stream_mode("events")
```

## Event Types

| Event | Description | Payload |
|-------|-------------|---------|
| `token` | LLM output token | `{content}` |
| `node_start` | Chain begins | `{name}` |
| `node_end` | Chain completes | `{name, output}` |
| `tool_call` | Tool invoked | `{name, input}` |
| `tool_result` | Tool returns | `{name, output}` |
| `checkpoint` | State saved | `{event, name}` |
| `done` | Run complete | `{}` |

## Checkpoint State

The final checkpoint from `invoke()` stores the result in `context.result`.
For example, `AIMessage(content="Booked")` becomes `{"output": "Booked", "type": "ai"}`.
Pydantic models use `model_dump(mode="json")`, and dictionaries stay unchanged.
The caller still receives the original result.

Here is an example of a streaming checkpoint in events mode.

```python
{
    "state": {...},  # Accumulated chain state
    "tool_calls": [
        {"name": "search", "output": "..."},
    ],
    "context": {
        "last_event": "on_chain_end",
        "event_name": "LLMChain",
    },
}
```

**Checkpoint Triggers (configurable):**
- `on_chain_end` - After each chain step completes
- `on_tool_end` - After each tool call
- Custom events via `checkpoint_events` parameter

**Resume Behavior:**
When resuming, the adapter:
1. Merges checkpoint state with new input
2. Sets `_is_resumed = True` on the run context
3. Emits a `NODE_START` event with `name: "__resume__"`

## Migration from LangServe

### Step 1: Remove LangServe

```python
# Before
from langserve import add_routes
add_routes(app, chain, path="/summarize")

# After - remove langserve import and add_routes call
```

### Step 2: Add FastAgentic

```python
from fastagentic import App, agent_endpoint
from fastagentic.adapters.langchain import LangChainAdapter

app = App(...)

@agent_endpoint(path="/summarize", runnable=LangChainAdapter(chain))
async def summarize(text: str) -> str:
    pass
```

### What You Gain

| Feature | LangServe | FastAgentic |
|---------|-----------|-------------|
| REST endpoints | Yes | Yes |
| MCP protocol | No | Yes |
| OAuth2 auth | No | Yes |
| Durable checkpoints | No | Yes |
| Cost tracking | No | Yes |
| Multi-framework | No | Yes |

## Common Patterns

### RAG Pipeline

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

retriever = Chroma(embedding_function=OpenAIEmbeddings()).as_retriever()

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)

@agent_endpoint(path="/qa", runnable=LangChainAdapter(chain), stream=True)
async def qa(question: str) -> str:
    pass
```

### Tool-Using Agent

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.tools import DuckDuckGoSearchRun

tools = [DuckDuckGoSearchRun()]
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)

@agent_endpoint(
    path="/search",
    runnable=LangChainAdapter(executor),
    stream=True,
    durable=True,
)
async def search(query: str) -> str:
    pass
```

## Next Steps

- [Adapters Overview](index.md) - Compare adapters
- [LangGraph Adapter](langgraph.md) - For stateful workflows
- [PydanticAI Adapter](pydanticai.md) - For type-safe agents
