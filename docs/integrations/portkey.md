# Portkey Integration

[Portkey](https://portkey.ai) is an AI gateway providing fallbacks, caching, load balancing, and observability for LLM calls. FastAgentic integrates via `PortkeyIntegration` (hooks are provided by `PortkeyHook` using `PortkeyConfig`).

## Installation

```bash
pip install portkey-ai
```

## Quick Start

```python
from fastagentic import App
from fastagentic.integrations.portkey import PortkeyIntegration

app = App(
    integrations=[
        PortkeyIntegration(api_key="pk-..."),
    ],
)
```

Environment variables are read automatically:

```bash
export PORTKEY_API_KEY="pk-..."
export PORTKEY_VIRTUAL_KEY="vk-..."
```

```python
from fastagentic import App
from fastagentic.integrations.portkey import PortkeyIntegration

app = App(integrations=[PortkeyIntegration()])
```

## Configuration

`PortkeyIntegration` accepts:

| Argument | Description |
|----------|-------------|
| `api_key` | Portkey API key |
| `virtual_key` | Portkey virtual key for the provider |
| `config_id` | Saved Portkey config id |
| `config` | Inline routing config (fallbacks, cache, ...) |
| `cache_mode` | `"simple"` or `"semantic"` |
| `retry_attempts` | Retry attempts (default 3) |
| `timeout` | Request timeout in ms (default 60000) |
| `metadata` | Extra metadata attached to requests |

Example with fallbacks and semantic caching:

```python
from fastagentic import App
from fastagentic.integrations.portkey import PortkeyIntegration

app = App(
    title="My Agent",
    integrations=[
        PortkeyIntegration(
            api_key="pk-...",
            config={
                "strategy": {"mode": "fallback"},
                "targets": [
                    {"virtual_key": "openai-key"},
                    {"virtual_key": "anthropic-key"},
                ],
                "cache": {"mode": "semantic"},
            },
        )
    ],
)
```

## Using the client directly

```python
from fastagentic.integrations.portkey import PortkeyIntegration

portkey = PortkeyIntegration(api_key="pk-...")
client = portkey.get_client()
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello"}],
)
```

For frameworks that expect an OpenAI-compatible client:

```python
openai_client = portkey.create_openai_client()
```

## Components

- `PortkeyIntegration` — integration that registers the hook and exposes the client.
- `PortkeyHook` — adds Portkey headers to LLM requests.
- `PortkeyConfig` — configuration dataclass used by the hook.

## Next Steps

- [Reliability Guide](../reliability.md)
- [Choosing Integrations](../guides/choosing-integrations.md)
