# Lakera Integration

[Lakera Guard](https://lakera.ai) provides prompt injection detection and content moderation. FastAgentic integrates via the `LakeraHook` for real-time protection.

## Installation

```bash
pip install fastagentic[lakera]
```

## Quick Start

```python
from fastagentic import App
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

app = App(
    title="My Agent",
    hooks=[LakeraHook(LakeraConfig())],
)
```

Set `LAKERA_API_KEY` in the environment before serving requests.

## Configuration

### Environment Variables

```bash
export LAKERA_API_KEY="..."
```

### Options

Pass a `LakeraConfig` instance to `LakeraHook`.

| Option | Description | Default |
|--------|-------------|---------|
| `api_key` | Lakera API key, or read `LAKERA_API_KEY` | None |
| `block_on_detect` | Reject detections and API errors | True |
| `check_input` | Check incoming requests and LLM inputs | True |
| `check_output` | Check LLM outputs | True |
| `log_detections` | Log detections | True |
| `timeout` | HTTP timeout in seconds | 5.0 |

The API determines the returned categories. The current implementation
does not send category filters or confidence thresholds to the service.

## What Gets Checked

The hook scans incoming requests and tool inputs, and, where dispatched
by an adapter or `dispatch_llm_call`, LLM inputs and outputs. It does not
implement `on_response`, so endpoint output validation requires a separate hook.

## Detection Behavior

### Reject (Default)

```python
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

guard = LakeraHook(LakeraConfig(block_on_detect=True))
```

Flagged request, LLM input and tool input content is rejected. Flagged LLM
output returns a modification with filtered text; callbacks that cannot
apply a modification stop the run instead. Endpoint request rejection is
returned as HTTP 403.

### Observe Only

```python
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

guard = LakeraHook(LakeraConfig(block_on_detect=False))
```

Detections are recorded in hook context metadata and checks proceed.
This mode is not an enforcement boundary.

## Per-Endpoint Configuration

**Not yet supported:** per-endpoint hook arguments on `agent_endpoint`.
Use an app-level hook. To use different policies for different endpoints,
implement a `Hook` subclass that selects the policy using `ctx.endpoint`.

```python
from fastagentic import App
from fastagentic.integrations.lakera import LakeraConfig, LakeraHook

app = App()
app.add_hook(LakeraHook(LakeraConfig(check_input=True, check_output=True)))
```

## Fail-Open vs Fail-Closed

Default `block_on_detect=True` treats a missing API key or HTTP failure
as a detection. Setting it to `False` allows checks to proceed when the API fails.
Prefer fail-closed for production enforcement.

## Troubleshooting

- Check that `LAKERA_API_KEY` is set and valid.
- Review detection logs and configure the HTTP timeout as appropriate.
- Test input and output event coverage for your adapter.
- Caching, per-endpoint lists and rate-limit queue options are not
  exposed by the current Lakera hook.

## Next Steps

- [Lakera Docs](https://docs.lakera.ai)
- [Guardrails AI Integration](guardrails-ai.md)
- [Security Guide](../operations/security/index.md)
