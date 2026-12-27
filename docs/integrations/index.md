# Integrations

FastAgentic integrates with best-of-breed tools for observability, guardrails, memory, evaluation, and more. Rather than building everything from scratch, we provide hooks and providers to connect your agents with specialized solutions.

## Philosophy

> FastAgentic owns the deployment layer. Specialized tools handle their domains better.

We build hooks. You choose the tools.

## Current Integrations

### Observability

Track LLM calls, token usage, costs, and trace agent execution.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Langfuse](langfuse.md)** | LLM tracing, prompt analytics, cost tracking | ✅ Stable |
| OTEL (built-in) | OpenTelemetry span export | ✅ Stable |

### Guardrails & Security

Protect against prompt injection, validate outputs, enforce content policies.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Lakera](lakera.md)** | Prompt injection detection, content moderation | ✅ Stable |

### Memory

Persistent user memory, session context, and conversation history.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Mem0](mem0.md)** | Persistent user memory across sessions | ✅ Stable |

### LLM Gateway

Rate limiting, fallbacks, caching, and multi-provider routing.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Portkey](portkey.md)** | Gateway with fallbacks, caching, load balancing | ✅ Stable |

### Evaluation

Score agent outputs, track experiments, measure quality.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Braintrust](braintrust.md)** | Experiment tracking, scoring, datasets | Planned |

---

## Future Integrations (Roadmap)

The following integrations are planned for future releases:

| Integration | Category | Description |
|-------------|----------|-------------|
| Logfire | Observability | PydanticAI native observability, structured logging |
| Datadog | Observability | APM integration, dashboards, alerting |
| Guardrails AI | Guardrails | Output validation with RAIL specs |
| NeMo Guardrails | Guardrails | Conversational guardrails, topic control |
| Zep | Memory | Session memory with auto-summarization |
| LiteLLM | Gateway | Multi-provider routing, unified API |
| LangSmith | Evaluation | Trace-based evaluation, feedback |
| HumanLayer | HITL | Multi-channel approval (Slack, Email) |
| PromptLayer | Prompt Mgmt | Versioning, A/B testing, analytics |
| Agenta | Prompt Mgmt | Prompt + eval workflow |

Contributions are welcome! See [Building Custom Integrations](#building-custom-integrations) to get started.

---

## Quick Start

### Install Integration

```bash
# Observability
pip install fastagentic[langfuse]

# Guardrails
pip install fastagentic[lakera]

# Memory
pip install fastagentic[mem0]
pip install fastagentic[redis]

# All first-class integrations
pip install fastagentic[integrations]
```

### Configure Hooks

```python
from fastagentic import App
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook
from fastagentic.memory import RedisProvider

app = App(
    title="My Agent",
    version="1.0.0",
    hooks=[LakeraHook(LakeraConfig())],
    memory=RedisProvider(url="redis://localhost:6379"),
)
```

Set `LAKERA_API_KEY` and install the Redis extra for the memory provider.
The configured hooks apply to all endpoints.

### Per-Endpoint Hooks

**Not yet supported.** Use `App(hooks=[...])` or `app.add_hook(...)`.
Implement the desired lifecycle methods in a `Hook` subclass instead of
passing `pre_hooks`, `post_hooks`, or `eval_hooks` to `agent_endpoint`.

---

## Configuration Patterns

### Environment Variables

Set credentials in the environment before initializing the relevant provider.

```bash
export LAKERA_API_KEY="..."
```

```python
from fastagentic import App
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

app = App(hooks=[LakeraHook(LakeraConfig())])
```

### Configuration File

Read your own application's configuration and construct the integration
configuration objects explicitly. There is no built-in `App.from_config`
loader for this hook configuration.

---

## Hook Execution Model

Hook instances are dispatched in app registration order; asynchronous
methods are awaited. The `on_request` and `on_response` events support
input and output checks. LLM events run where the adapter dispatches them
or where an agent explicitly uses `dispatch_llm_call`.

**Not yet supported:** separate fire-and-forget evaluation hooks.
Run non-critical, expensive scoring outside the request path in your
own background worker.

### Error Handling

The hook dispatcher fails closed on errors. Lakera has an integration-specific
setting for API errors and detections:

```python
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

strict = LakeraHook(LakeraConfig(block_on_detect=True))
observe_only = LakeraHook(LakeraConfig(block_on_detect=False))
```

---

## Building Custom Integrations

### Hook Interface

```python
from fastagentic import App
from fastagentic.hooks import Hook, HookContext, HookResult

class MyCustomHook(Hook):
    async def on_llm_end(self, ctx: HookContext) -> HookResult:
        if ctx.usage:
            print(ctx.model, ctx.usage.total_tokens)
        return HookResult.proceed()

app = App(hooks=[MyCustomHook()])
```

### Provider Interface

For a custom memory provider, implement the `MemoryProvider` methods
`add`, `search`, `get`, `get_all`, `update`, `delete` and `delete_all`.
See the built-in Redis provider as a working implementation.

```python
from fastagentic import App
from fastagentic.memory import MemoryProvider, RedisProvider

memory: MemoryProvider = RedisProvider(url="redis://localhost:6379")
app = App(memory=memory)
```

### Publishing

Community integrations can be published as separate packages:

```
fastagentic-myintegration/
├── fastagentic_myintegration/
│   ├── __init__.py
│   └── hook.py
├── pyproject.toml
└── README.md
```

Register in `pyproject.toml`:

```toml
[project.entry-points."fastagentic.integrations"]
myintegration = "fastagentic_myintegration:MyHook"
```

---

## Integration Matrix

| Integration | on_request | on_llm_* | on_tool_* | on_response | on_error | Memory |
|-------------|:----------:|:--------:|:---------:|:-----------:|:--------:|:------:|
| Langfuse | | ✓ | ✓ | | ✓ | |
| Lakera | | ✓ | | | | |
| Mem0 | | | | | | ✓ |
| Portkey | | ✓ | | | | |
| Braintrust (planned) | | | | | | |

---

## Next Steps

Choose an integration to get started:

- [Langfuse](langfuse.md) — Most popular for LLM observability
- [Lakera](lakera.md) — Essential for production security
- [Mem0](mem0.md) — Best for persistent user memory

Or read the [Hooks Architecture](../hooks.md) to understand how integrations work under the hood.
