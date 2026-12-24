# Integrations

FastAgentic integrates with best-of-breed tools for observability, guardrails, memory, evaluation, and more. Rather than building everything from scratch, we provide hooks and providers to connect your agents with specialized solutions.

## Philosophy

> FastAgentic owns the deployment layer. Specialized tools handle their domains better.

We build hooks. You choose the tools.

## Integration Categories

### Observability

Track LLM calls, token usage, costs, and trace agent execution.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Langfuse](langfuse.md)** | LLM tracing, prompt analytics, cost tracking | v0.3 |
| **Logfire** _(planned)_ | PydanticAI native observability, structured logging | v0.3 |
| **Datadog** _(planned)_ | APM integration, dashboards, alerting | v0.3 |
| OTEL (built-in) | OpenTelemetry span export | v0.1 |

### Guardrails & Security

Protect against prompt injection, validate outputs, enforce content policies.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Lakera](lakera.md)** | Prompt injection detection, content moderation | v0.3 |
| **Guardrails AI** _(planned)_ | Output validation with RAIL specs | v0.3 |
| **NeMo Guardrails** _(planned)_ | Conversational guardrails, topic control | v0.3 |

### Memory

Persistent user memory, session context, and conversation history.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Mem0](mem0.md)** | Persistent user memory across sessions | v0.3 |
| **Zep** _(planned)_ | Session memory with auto-summarization | v0.3 |
| Redis (built-in) | Simple key-value memory | v0.2 |

### LLM Gateway

Rate limiting, fallbacks, caching, and multi-provider routing.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Portkey](portkey.md)** | Gateway with fallbacks, caching, load balancing | v0.3 |
| **LiteLLM** _(planned)_ | Multi-provider routing, unified API | v0.3 |
| Simple limiter (built-in) | Basic RPM/TPM rate limiting | v0.3 |

### Evaluation

Score agent outputs, track experiments, measure quality.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **[Braintrust](braintrust.md)** | Experiment tracking, scoring, datasets | Planned |
| **LangSmith** _(planned)_ | Trace-based evaluation, feedback | v0.4 |
| **Maxim** _(planned)_ | Production eval pipelines | v0.4 |

### Human-in-the-Loop

Approval workflows, human escalation, interactive sessions.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **HumanLayer** _(planned)_ | Multi-channel approval (Slack, Email) | v0.4 |
| Webhooks (built-in) | Custom approval endpoints | v0.4 |

### Prompt Management

Version control, A/B testing, and prompt deployment.

| Integration | What It Does | Status |
|-------------|--------------|--------|
| **PromptLayer** _(planned)_ | Versioning, A/B testing, analytics | v0.4 |
| **Latitude** _(planned)_ | Prompt CMS, publishing workflow | v0.4 |
| **Agenta** _(planned)_ | Prompt + eval workflow | v0.4 |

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
| Logfire | ✓ | ✓ | ✓ | ✓ | ✓ | |
| Datadog | ✓ | ✓ | ✓ | ✓ | ✓ | |
| Lakera | | ✓ | | | | |
| Guardrails AI | | | | ✓ | | |
| NeMo | | ✓ | | ✓ | | |
| Mem0 | | | | | | ✓ |
| Zep | | | | | | ✓ |
| Portkey | | ✓ | | | | |
| Braintrust (planned) | | | | | | |

---

## Next Steps

Choose an integration to get started:

- [Langfuse](langfuse.md) — Most popular for LLM observability
- [Lakera](lakera.md) — Essential for production security
- [Mem0](mem0.md) — Best for persistent user memory

Or read the [Hooks Architecture](../hooks.md) to understand how integrations work under the hood.
