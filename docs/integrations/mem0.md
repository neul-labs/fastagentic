# Mem0 Integration

[Mem0](https://mem0.ai) provides persistent memory for AI agents, enabling personalization across sessions. FastAgentic integrates via the `Mem0Integration` class; its memory-provider interface is `Mem0MemoryProvider` (`Mem0Integration.as_memory_provider()`).

## Installation

```bash
pip install mem0ai
```

## Quick Start

```python
from fastagentic import App
from fastagentic.integrations.mem0 import Mem0Integration

app = App(
    integrations=[
        Mem0Integration(api_key="m0-..."),
    ],
)
```

Like other integration classes, `Mem0Integration` also works as a memory
provider directly:

```python
from fastagentic import App
from fastagentic.integrations.mem0 import Mem0Integration

memory = Mem0Integration(api_key="m0-...").as_memory_provider()
app = App(memory=memory)
```

## Configuration

`Mem0Integration` accepts:

| Argument | Default | Description |
|----------|---------|-------------|
| `api_key` | `MEM0_API_KEY` | Mem0 API key |
| `org_id` / `project_id` | `None` | Mem0 organization / project identifiers |
| `auto_add` | `True` | Add memories extracted from conversations |
| `auto_search` | `True` | Search relevant memories before LLM calls |
| `search_limit` | `5` | Maximum memories to retrieve |
| `search_threshold` | `0.7` | Minimum semantic similarity score |

## Components

- `Mem0Integration` — wires memory extraction and retrieval into the app.
- `Mem0Hook` — hook that searches and stores memories around LLM calls.
- `Mem0MemoryProvider` — implements `MemoryProvider` for `App(memory=...)`.

`Mem0MemoryProvider` is constructed from a Mem0 client and a `Mem0Config`
rather than an API key directly; for most applications use
`Mem0Integration(api_key=...).as_memory_provider()`.
