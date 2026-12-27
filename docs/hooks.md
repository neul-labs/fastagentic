# Hooks Architecture

FastAgentic provides a fine-grained hook system that allows you to intercept, observe, and modify agent execution at multiple lifecycle points. Hooks enable integration with external tools for observability, guardrails, evaluation, and memory without coupling your agent logic to specific vendors.

## Philosophy

FastAgentic owns the deployment layer. Specialized tools handle their domains better:

- **Observability** → Langfuse, Logfire, Datadog
- **Guardrails** → Lakera, Guardrails AI, NeMo
- **Evaluation** → Braintrust, LangSmith
- **Memory** → Mem0, Zep

Hooks are the integration points. You choose the tools.

## Hook Lifecycle

```
Request Flow
════════════════════════════════════════════════════════════════════

  ┌─────────────┐
  │  on_request │ ← Transform/validate incoming request
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐     ┌─────────────────┐
  │on_llm_start │ ──► │ Guardrail Hooks │ ← Pre-LLM checks (Lakera)
  └──────┬──────┘     └─────────────────┘
         │
         ▼
  ┌─────────────┐     ┌─────────────────┐
  │on_tool_call │ ──► │ Tool Validation │ ← Per-tool interception
  └──────┬──────┘     └─────────────────┘
         │
         ▼
  ┌──────────────┐
  │on_tool_result│ ← Tool output processing
  └──────┬───────┘
         │
         ▼
  ┌─────────────┐     ┌─────────────────┐
  │ on_llm_end  │ ──► │   Eval Hooks    │ ← Post-LLM scoring (Braintrust)
  └──────┬──────┘     └─────────────────┘
         │
         ▼
  ┌─────────────┐
  │on_checkpoint│ ← Durability snapshot (if durable=True)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐     ┌─────────────────┐
  │ on_response │ ──► │ Output Guardrails│ ← Response validation
  └─────────────┘     └─────────────────┘


Error Flow
════════════════════════════════════════════════════════════════════

  ┌─────────────┐
  │  on_error   │ ← Capture and log errors
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  on_retry   │ ← Before retry attempt (if RetryPolicy configured)
  └──────┬──────┘
         │
         ▼
      Resume flow or fail


LangGraph-Specific
════════════════════════════════════════════════════════════════════

  ┌───────────────┐
  │ on_node_enter │ ← Before node execution
  └───────┬───────┘
          │
          ▼
    [Node Execution]
          │
          ▼
  ┌──────────────┐
  │ on_node_exit │ ← After node execution, before next node
  └──────────────┘
```

## Where hooks run

FastAgentic dispatches hooks at these points. A hook that returns
`HookResult.reject(...)` stops the action. A hook that raises also stops it:
hooks fail closed.

| Hook | Dispatched by | On reject |
|------|---------------|-----------|
| `on_request` | every `@agent_endpoint` route | HTTP 403, the agent does not run |
| `on_response` | every `@agent_endpoint` route | HTTP 403, the result is not returned |
| `on_error` | every `@agent_endpoint` route and `App.call_tool` | the error response is returned |
| `on_tool_call` | `App.call_tool`, the MCP HTTP and stdio servers, LangChain/LangGraph tools | the tool does not run (HTTP 403 or an MCP error result) |
| `on_tool_result` | same as `on_tool_call` | the result is not returned |
| `on_llm_start` | LangChain and LangGraph adapters, `dispatch_llm_call` | the model is not called |
| `on_llm_end` | LangChain and LangGraph adapters, `dispatch_llm_call` | the response is not returned |
| `on_node_enter` / `on_node_exit` | LangGraph adapter | the run stops |
| `on_checkpoint` / `on_resume` | adapter checkpoint and resume path | the run stops |
| `on_startup` / `on_shutdown` | app lifespan | n/a |

`HookResult.skip(...)` on `on_request`, `on_tool_call`, `on_llm_start` and
`on_node_enter` means the action does not happen, so it is enforced like a
rejection.

A rejection raises `fastagentic.hooks.HookRejectedError` in Python code
(for example from `App.call_tool`).

### Not dispatched yet

`on_retry`, `on_memory_add`, `on_memory_search` and the CrewAI
`on_agent_*` / `on_task_*` hooks have no dispatch point yet. The
PydanticAI, CrewAI, AutoGen, DSPy, LlamaIndex and Semantic Kernel adapters
do not dispatch `on_llm_*` or `on_node_*` yet. FastAgentic warns with a
`RuntimeWarning` when such a hook is registered, so a guardrail never fails
open in silence. In your own agent code, wrap an LLM call in
`dispatch_llm_call` to run the LLM hooks around it:

```python
from fastagentic.hooks import dispatch_llm_call

reply = await dispatch_llm_call(
    ctx,                                   # the AgentContext of the run
    lambda messages: client.chat(messages=messages),
    messages=[{"role": "user", "content": question}],
    model="my-model",
)
```

Through LangChain callbacks a hook cannot replace data, so a
`HookResult.modify(...)` from `on_llm_*`, `on_tool_*` or `on_node_*` stops
the run there instead of passing the unmodified data on.

## Hook Types

### Lifecycle Hooks

Core hooks that fire during agent execution:

| Hook | When | Use Cases |
|------|------|-----------|
| `on_request` | Request received | Auth enrichment, input validation, rate limiting |
| `on_response` | Response ready | Output filtering, response transformation |
| `on_llm_start` | Before LLM call | Prompt logging, guardrail checks |
| `on_llm_end` | After LLM call | Token tracking, cost attribution, eval scoring |
| `on_tool_call` | Before tool execution | Tool authorization, parameter validation |
| `on_tool_result` | After tool execution | Result caching, output filtering |
| `on_checkpoint` | Checkpoint created | Durability logging, state inspection |
| `on_resume` | Resuming from checkpoint | State validation, context refresh |
| `on_error` | Error occurred | Error logging, alerting, recovery |
| `on_retry` | Before retry | Backoff logging, circuit breaker checks |

### Framework-Specific Hooks

Additional hooks for specific adapters:

| Hook | Adapter | When |
|------|---------|------|
| `on_node_enter` | LangGraph | Before graph node execution |
| `on_node_exit` | LangGraph | After graph node execution |
| `on_agent_start` | CrewAI | Before individual agent in crew |
| `on_agent_end` | CrewAI | After individual agent in crew |
| `on_task_start` | CrewAI | Before crew task |
| `on_task_end` | CrewAI | After crew task |

## Registering Hooks

### Via App Configuration

Register hook instances on the application, with a configuration object
when required by the hook.

```python
from fastagentic import App
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

app = App(
    title="My Agent",
    hooks=[LakeraHook(LakeraConfig())],
)
```

Set `LAKERA_API_KEY` before serving requests. The default Lakera configuration
rejects flagged input, filters flagged LLM output and fails closed on API errors. See the
[Lakera guide](integrations/lakera.md) for details.

### Adding Hooks After App Construction

```python
from fastagentic import App, agent_endpoint
from fastagentic.hooks import Hook, HookContext, HookResult

class RequestLogHook(Hook):
    async def on_request(self, ctx: HookContext) -> HookResult:
        print(f"Request to {ctx.endpoint}")
        return HookResult.proceed()

@agent_endpoint(path="/triage")
async def triage(body: dict, ctx=None) -> dict:
    return {"received": body}

app = App()
app.add_hook(RequestLogHook())
```

**Not yet supported:** per-endpoint hook lists. `agent_endpoint` does not
accept `pre_hooks`, `post_hooks`, or `eval_hooks`. Registered app hooks
run for all endpoints at the lifecycle points that are dispatched.

### Via Decorator

```python
from fastagentic.hooks import HookContext, hook

@hook("on_llm_end")
async def log_tokens(ctx: HookContext):
    if ctx.usage:
        print(f"Tokens used: {ctx.usage.total_tokens}")
```

## Hook Context

Every hook receives a `HookContext` with relevant metadata:

```python
from fastagentic.hooks import HookContext, hook

@hook("on_llm_end")
async def my_hook(ctx: HookContext):
    # Run information
    ctx.run_id          # Unique run identifier
    ctx.endpoint        # Endpoint path

    # User information
    ctx.user            # Authenticated user (if OIDC configured)

    # Request/Response
    ctx.request         # Original request data
    ctx.response        # Response data (in post hooks)

    # LLM-specific (in on_llm_* hooks)
    ctx.model           # Model name
    ctx.messages        # Messages sent to LLM
    ctx.usage           # Token usage and cost
    if ctx.usage:
        ctx.usage.input_tokens
        ctx.usage.output_tokens
        ctx.usage.total_tokens
        ctx.usage.cost

    # Tool-specific (in on_tool_* hooks)
    ctx.tool_name       # Tool being called
    ctx.tool_input      # Tool arguments
    ctx.tool_output     # Tool result (in on_tool_result)

    # Graph-specific (in on_node_* hooks)
    ctx.node_name       # Current node
    ctx.node_input      # Node input
    ctx.node_output     # Node output

    # Error (in on_error/on_retry)
    ctx.error           # Exception object
    ctx.retry_count     # Current retry attempt

    # Metadata
    ctx.metadata        # Custom metadata dict (mutable)
```

## Hook Return Values

Hooks can return values to modify execution:

```python
from fastagentic.hooks import HookContext, HookResult, hook

@hook("on_request")
async def validate_input(ctx: HookContext) -> HookResult:
    if contains_pii(ctx.request):
        # Block execution
        return HookResult.reject("Request contains PII")

    # Modify request
    return HookResult.modify(sanitize(ctx.request))

@hook("on_tool_call")
async def authorize_tool(ctx: HookContext) -> HookResult:
    if ctx.tool_name == "delete_record" and (not ctx.user or "admin" not in ctx.user.roles):
        # Skip this tool call
        return HookResult.skip("Unauthorized tool access")

    # Continue normally
    return HookResult.proceed()

@hook("on_response")
async def filter_output(ctx: HookContext) -> HookResult:
    # Modify response before returning
    filtered = redact_sensitive(ctx.response)
    return HookResult.modify(filtered)
```

### HookResult Options

| Result | Effect |
|--------|--------|
| `HookResult.proceed()` | Continue execution normally |
| `HookResult.modify(...)` | Continue with modified data |
| `HookResult.skip(reason)` | Skip current operation (tool/node) |
| `HookResult.reject(reason)` | Abort execution with error |
| `HookResult.retry(max_retries)` | Return retry request (not automatically retried by dispatcher) |

## Async vs Sync Execution

Hook functions may be synchronous or asynchronous. The dispatcher awaits
an asynchronous hook before proceeding, and runs registered hooks in order.
An `async def` does not make a hook fire-and-forget.

**Not yet supported:** non-blocking evaluation hooks or a separate async
hook mode. Keep inline checks fast; run expensive evaluations outside the
request path using your own background processing.

## Writing Custom Hooks

### Simple Function Hook

```python
from fastagentic.hooks import hook, HookContext

@hook("on_llm_end")
async def track_costs(ctx: HookContext):
    if ctx.usage:
        print(ctx.model, ctx.usage.total_tokens, ctx.usage.cost)
```

### Hook Class

Subclass `Hook` and override only the lifecycle methods you need.

```python
from fastagentic import App
from fastagentic.hooks import Hook, HookContext, HookResult

class CostAlertHook(Hook):
    def __init__(self, token_threshold: int):
        self.token_threshold = token_threshold

    async def on_llm_end(self, ctx: HookContext) -> HookResult:
        if ctx.usage and ctx.usage.total_tokens > self.token_threshold:
            print(f"Run {ctx.run_id} exceeded its token threshold")
        return HookResult.proceed()

app = App(hooks=[CostAlertHook(token_threshold=1000)])
```

### Multi-Hook Class

```python
from fastagentic.hooks import Hook, HookContext, HookResult

class ObservabilityHook(Hook):
    async def on_request(self, ctx: HookContext) -> HookResult:
        print(f"Started {ctx.run_id}")
        return HookResult.proceed()

    async def on_response(self, ctx: HookContext) -> HookResult:
        print(f"Finished {ctx.run_id}")
        return HookResult.proceed()

    async def on_error(self, ctx: HookContext) -> HookResult:
        print(f"Failed {ctx.run_id}: {type(ctx.error).__name__}")
        return HookResult.proceed()
```

## Fail-Open vs Fail-Closed

The dispatcher fails closed when a hook raises or rejects. Some integrations
have their own configuration for handling API errors. Lakera uses
`block_on_detect` (not a generic hook failure-mode enum).

```python
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

# Block detections and API failures (default).
strict = LakeraHook(LakeraConfig(block_on_detect=True))

# Log detections and API errors without blocking.
observe_only = LakeraHook(LakeraConfig(block_on_detect=False))
```

Prefer blocking mode for security enforcement.

## Hook Ordering

App hook instances run in registration order for each dispatched event,
followed by functions registered with `@hook`. Rejection can stop dispatch
before later hooks run.

**Not yet supported:** endpoint-specific hook ordering and separate
non-blocking evaluation lists.

## Built-in Hooks

FastAgentic includes simple built-in hooks:

| Hook | Purpose |
|------|---------|
| `CostTrackingHook` | Basic token/cost counters |
| `AuditHook` | Structured audit logging |

For advanced use cases, use first-class integrations.

## First-Class Integrations

See [Integrations Guide](integrations/index.md) for detailed setup:

| Integration | Hooks Provided | Purpose |
|-------------|----------------|---------|
| [Langfuse](integrations/langfuse.md) | `on_llm_*`, `on_tool_*` | LLM observability |
| [Logfire](integrations/logfire.md) | All hooks | PydanticAI tracing |
| [Lakera](integrations/lakera.md) | `on_llm_start` | Prompt injection detection |
| [Guardrails AI](integrations/guardrails.md) | `on_response` | Output validation |
| [Mem0](integrations/mem0.md) | Memory provider | Persistent memory |
| [Braintrust](integrations/braintrust.md) _(planned)_ | External evaluation | Experiment tracking |

## Performance Considerations

1. **Keep hooks fast** — Hooks are awaited and add latency to requests.
2. **Offload expensive evaluations** using an independently managed queue.
3. **Batch operations** in hooks when possible.
4. **Set timeouts** on external API calls in hooks.
5. **Measure hook latency** in your application.

## Next Steps

- [Integrations Index](integrations/index.md) — Setup guides for each integration
- [Observability Guide](operations/observability/index.md) — Monitoring and tracing
- [Security Guide](operations/security/index.md) — Guardrails and compliance
