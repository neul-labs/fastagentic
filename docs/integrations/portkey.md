# Portkey Integration

[Portkey](https://portkey.ai) is an AI gateway providing fallbacks, caching, load balancing, and observability for LLM calls. FastAgentic ships a hook-based integration: `PortkeyIntegration` (an `Integration` you register on the app) and `PortkeyHook` (which adds Portkey headers to LLM requests).

## Installation

```bash
pip install portkey-ai
```

## Quick Start

```python
from fastagentic import App
from fastagentic.integrations import PortkeyIntegration

app = App(
    title="My Agent",
    integrations=[
        PortkeyIntegration(
            api_key="pk-...",
            virtual_key="vk-...",
            config_id="pc-...",
        )
    ],
)
```

The integration builds a `PortkeyConfig` and registers `PortkeyHook`, which on each LLM call creates Portkey headers (trace id, metadata, virtual key/config id) and stores them in `ctx.metadata["portkey_headers"]` for the adapter to send.

## Configuration

`PortkeyIntegration` accepts:

| Argument | Description |
|----------|-------------|
| `api_key` | Portkey API key (falls back to `PORTKEY_API_KEY`) |
| `virtual_key` | Default Portkey virtual key |
| `config_id` | Portkey config id (`pc-...`) |
| `config` | Inline Portkey config dict |
| `cache_mode` | `simple` or `semantic` |
| `retry_attempts` | Retry attempts (default `3`) |
| `timeout` | Timeout in milliseconds (default `60000`) |
| `metadata` | Extra metadata attached to requests |
| `trace_id_prefix` | Prefix for trace ids (default `fastagentic`) |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `PORTKEY_API_KEY` | Portkey API key used when `api_key` is not passed |

## Fallbacks and Routing

Portkey fallbacks, caching, load balancing and routing are configured through Portkey itself, passed as the `config` dict (or referenced with `config_id`):

```python
app = App(
    title="My Agent",
    integrations=[
        PortkeyIntegration(
            api_key="pk-...",
            config={
                "strategy": {"mode": "fallback"},
                "targets": [
                    {"virtual_key": "openai"},
                    {"virtual_key": "anthropic"},
                ],
                "retry": {"attempts": 3, "on_status_codes": [429, 500, 502, 503]},
                "cache": {"mode": "semantic", "max_age": 3600},
            },
        )
    ],
)
```

## Troubleshooting

### Headers not reaching the provider

`PortkeyHook` only creates headers when `portkey-ai` is installed. Check the log for a missing `createHeaders` and install the package.

### Gateway features not applying

The `config` passed in `PortkeyIntegration` must match Portkey's own schema; this integration forwards it, it does not interpret it.

## Next Steps

- [Mem0 integration](mem0.md) for long-term memory
- [Langfuse integration](langfuse.md) for observability
