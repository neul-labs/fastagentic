# Reliability Patterns

FastAgentic provides lightweight helpers for retries, circuit breaking, timeouts, fallbacks and rate limiting. They are plain Python objects and decorators: you call them yourself inside an endpoint or tool.

> **Planned:** passing retry, timeout and circuit breaker options to `@agent_endpoint` is tracked in [#80](https://github.com/neul-labs/fastagentic/issues/80). It is not supported yet.

In the examples, `call_llm` is a stub. Replace it with your real model call.

## Retry

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import RetryExhausted, RetryPolicy

policy = RetryPolicy(
    max_attempts=3,
    backoff="exponential",  # or "linear", "fixed"
    initial_delay_ms=1000,
    max_delay_ms=30000,
    multiplier=2.0,
    jitter=True,  # +/-25%
    retry_on=["rate_limit", "timeout", "server_error"],
)


async def call_llm(text: str) -> str:
    return f"analysis of {text}"  # stub


@agent_endpoint(path="/analyze")
async def analyze(text: str) -> str:
    try:
        return await policy.execute(call_llm, text)
    except RetryExhausted as e:
        return f"failed after {e.attempts} attempts: {e.last_error}"
```

`retry_on` entries are matched against the error's message and class name. Errors that match none are re-raised at once, except on the last attempt, where any error is wrapped in `RetryExhausted`.

| Backoff | Delay before the next attempt |
|---------|-------------------------------|
| `fixed` | `initial_delay` |
| `linear` | `initial_delay * attempt` |
| `exponential` | `initial_delay * multiplier^(attempt - 1)` |

The decorator form suits a tool. Apply it to an inner function, because the wrapper does not keep the function's name or signature, which `@tool` reads.

```python
from fastagentic import tool
from fastagentic.reliability import with_retry


@with_retry(max_attempts=3, initial_delay_ms=500)
async def call_llm(text: str) -> str:
    return f"summary of {text}"  # stub


@tool
async def summarize(text: str) -> str:
    """Summarize text."""
    return await call_llm(text)
```

## Circuit Breaker

Create the breaker once, at module level, so that its state is shared between requests. For several dependencies, keep a dict.

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import CircuitBreaker, CircuitOpenError

breakers = {
    "openai": CircuitBreaker(
        failure_threshold=5,
        failure_window_ms=60000,
        reset_timeout_ms=30000,
        half_open_requests=2,  # successes needed to close again
    ),
    "database": CircuitBreaker(failure_threshold=10),
}


async def call_llm(text: str) -> str:
    return f"answer to {text}"  # stub


@agent_endpoint(path="/external-api")
async def call_external(text: str) -> str:
    try:
        return await breakers["openai"].execute(call_llm, text)
    except CircuitOpenError:
        return "service unavailable, try again later"
```

| State | Behavior |
|-------|----------|
| `CLOSED` | Requests pass through |
| `OPEN` | Requests fail immediately until `reset_timeout_ms` has passed since the last failure |
| `HALF_OPEN` | Requests pass through; one failure reopens, `half_open_requests` successes close |

Every exception raised by the wrapped call counts as a failure. There is also a decorator, `with_circuit_breaker`:

```python
from fastagentic.reliability import with_circuit_breaker


@with_circuit_breaker(failure_threshold=5, reset_timeout_ms=30000)
async def call_llm(text: str) -> str:
    return text  # stub
```

## Timeout

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import Timeout, TimeoutExceeded

timeout = Timeout(total_ms=300000, llm_call_ms=60000, tool_call_ms=30000, checkpoint_ms=5000)


async def call_llm(text: str) -> str:
    return f"analysis of {text}"  # stub


@agent_endpoint(path="/analyze-with-timeout")
async def analyze(text: str) -> str:
    try:
        return await timeout.execute_llm_call(call_llm, text)
    except TimeoutExceeded as e:
        return f"timed out after {e.timeout_ms}ms"
```

| Method | Limit used | Default |
|--------|-----------|---------|
| `execute` | `total_ms` | 300000 |
| `execute_llm_call` | `llm_call_ms` | 60000 |
| `execute_tool_call` | `tool_call_ms` | 30000 |
| `execute_checkpoint` | `checkpoint_ms` | 5000 |

Each limit applies only to the call you pass to that method. A synchronous function that times out keeps running in its thread. The decorator form is `with_timeout`:

```python
from fastagentic.reliability import with_timeout


@with_timeout(timeout_ms=30000)
async def call_llm(text: str) -> str:
    return text  # stub
```

## Fallback

`FallbackChain` passes each model name to your function as the `model` keyword argument.

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import FallbackChain

chain = FallbackChain(
    primary="gpt-4o",
    fallbacks=[
        {"model": "gpt-4o-mini", "on": ["rate_limit", "timeout"]},
        {"model": "gpt-3.5-turbo", "on": ["server_error"]},
    ],
)


async def call_llm(text: str, model: str) -> str:
    return f"{model}: {text}"  # stub


@agent_endpoint(path="/critical")
async def critical_task(text: str) -> str:
    return await chain.execute_with_fallback(call_llm, text)
```

Models are tried in order. An error moves on to the next one if it matches any entry's `on` list.

`StrategyFallback` does the same with different functions:

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import StrategyFallback, with_timeout


@with_timeout(timeout_ms=30000)
async def full_agent(text: str) -> str:
    return f"full: {text}"  # stub


async def cached_lookup(text: str) -> str:
    return f"cached: {text}"  # stub


strategies = StrategyFallback(
    strategies=[
        {"name": "full", "func": full_agent},
        {"name": "cache", "func": cached_lookup},
    ]
)


@agent_endpoint(path="/flexible")
async def flexible_task(text: str) -> str:
    return await strategies.execute(text)
```

## Rate Limiting

`RateLimit` keeps counts in memory, so each process has its own limits.

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import RateLimit, RateLimitExceeded

limiter = RateLimit(rpm=10, tpm=10000, by="user")  # or "tenant", "ip", "global"


async def call_llm(text: str) -> str:
    return f"result for {text}"  # stub


@agent_endpoint(path="/expensive")
async def expensive_task(text: str, user_id: str) -> str:
    # In production, take the identifier from the authenticated user, not the input
    try:
        await limiter.check_request(user_id)
        await limiter.check_tokens(len(text) // 4, user_id)  # rough estimate
    except RateLimitExceeded as e:
        return f"limit {e.limit} reached, retry in {e.retry_after:.0f}s"
    return await call_llm(text)
```

## Combining Patterns

Wrap from the inside out: timeout each attempt, retry it, count the final failure in the breaker, and check the rate limit first.

```python
from fastagentic import agent_endpoint
from fastagentic.reliability import CircuitBreaker, RateLimit, RetryPolicy, Timeout

limiter = RateLimit(rpm=50)
breaker = CircuitBreaker(failure_threshold=5, reset_timeout_ms=30000)
policy = RetryPolicy(max_attempts=3, retry_on=["rate_limit", "timeout"])
timeout = Timeout(llm_call_ms=30000)


async def call_llm(text: str) -> str:
    return f"result for {text}"  # stub


async def attempt(text: str) -> str:
    return await timeout.execute_llm_call(call_llm, text)


@agent_endpoint(path="/resilient")
async def resilient_task(text: str) -> str:
    await limiter.check_request()
    return await breaker.execute(policy.execute, attempt, text)
```

## When to Use External Tools

FastAgentic's built-in patterns are intentionally simple. Use external tools when you need:

| Need | Use |
|------|-----|
| Complex retry policies (fibonacci, custom) | [Tenacity](https://github.com/jd/tenacity) |
| Distributed circuit breakers | [pybreaker](https://github.com/danielfm/pybreaker) + Redis |
| Advanced rate limiting | Redis + [limits](https://github.com/alisaifee/limits) |
| LLM-specific routing | [Portkey](https://portkey.ai), [LiteLLM](https://github.com/BerriAI/litellm) |
| Full observability | [Langfuse](https://langfuse.com), [Datadog](https://datadoghq.com) |

### Portkey Integration Example

`PortkeyIntegration` supplies a hook that builds Portkey headers before an LLM call and stores them in `ctx.metadata["portkey_headers"]`. Your LLM client must send them. It needs `pip install portkey-ai`, and `on_llm_start` is dispatched only for LangChain and LangGraph adapters or through `dispatch_llm_call`.

```python
from fastagentic import App
from fastagentic.integrations.portkey import PortkeyIntegration

portkey = PortkeyIntegration(api_key="...", config_id="your-config-id")
app = App(title="My Agent", hooks=portkey.get_hooks())
```

---

## Next Steps

- [Hooks Architecture](hooks.md) — Intercept requests and LLM calls
- [Integrations](integrations/index.md) — Portkey, LiteLLM setup
- [Observability](operations/observability/index.md) — Monitor your application
