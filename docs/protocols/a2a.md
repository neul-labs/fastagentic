# A2A Integration

FastAgentic implements the Agent-to-Agent (A2A) Protocol [v0.3](https://a2a-protocol.org/latest/specification/) for discovering agents and delegating tasks between them.

## What Ships Today

| Capability | Status | Notes |
|------------|--------|-------|
| Agent Card | ✅ | Served at `GET /.well-known/agent.json`, generated from endpoint metadata |
| Task creation | ✅ | `POST /a2a/tasks` |
| Task status | ✅ | `GET /a2a/tasks/{task_id}` |
| Task cancellation | ✅ | `DELETE /a2a/tasks/{task_id}` |
| Agent listing | ✅ | `GET /a2a/agents` |
| Health check | ✅ | `GET /a2a/ping` |
| Auth toggle | ✅ | `configure_a2a(app, require_auth=True)` |

Streaming, external agent registration, gRPC transport, signed cards and push
notifications are not implemented yet; see the Roadmap below.

## Quick Start

```python
from fastagentic import App, agent_endpoint
from fastagentic.protocols.a2a import configure_a2a

app = App(title="Support Triage", version="1.0.0")

# Registers the /a2a/* task, agent and ping routes.
configure_a2a(app)


@app.agent_endpoint(
    path="/triage",
    a2a_skill="support-triage",
)
async def triage(ticket: dict) -> dict:
    return {"priority": "high"}
```

## Working With Tasks (httpx)

```python
import httpx

base = "http://localhost:8000"

# Create a task for a registered skill
response = httpx.post(
    f"{base}/a2a/tasks",
    json={"skill": "support-triage", "input": {"title": "Printer is offline"}},
)
response.raise_for_status()
task_id = response.json()["task_id"]

# Poll the task until it finishes
task = httpx.get(f"{base}/a2a/tasks/{task_id}").json()
print(task["status"], task.get("result"))
```

## Agent Card

FastAgentic generates the Agent Card from your `@agent_endpoint` definitions
and serves it at `GET /.well-known/agent.json`. Skills correspond to the
`a2a_skill` names on your endpoints.

## A2A Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/.well-known/agent.json` | GET | Public Agent Card |
| `/a2a/tasks` | POST | Create a task for a registered skill |
| `/a2a/tasks/{task_id}` | GET | Get task status |
| `/a2a/tasks/{task_id}` | DELETE | Cancel a task |
| `/a2a/agents` | GET | List registered agents |
| `/a2a/ping` | GET | Health check |

## Configuration

```python
from fastagentic import App
from fastagentic.protocols.a2a import configure_a2a

app = App(title="Multi-Agent Platform", version="1.0.0")
configure_a2a(
    app,
    enabled=True,          # register or skip the A2A routes
    require_auth=False,    # require a Bearer token on requests
    protocols=["a2a/v0.3"],
    public_url=None,       # external base URL for the agent card
)
```

## Roadmap

The following A2A capabilities are planned and not available in the current
package. They are described here so readers know what to expect, but no
runnable snippets are shown until the APIs exist.

- **External agent registry and delegation** — registering and calling remote
  A2A agents, including client helpers for delegation and streaming.
- **Message parts** — typed text, file and data parts on task messages.
- **Advanced security** — OAuth2/OIDC schemes and signed agent cards.
- **gRPC transport** — an alternative to the HTTP/JSON route set.
- **Push notifications** — webhook delivery for task lifecycle events.

## Next Steps

- [MCP Implementation](mcp.md) - Model Context Protocol
- [Templates](../templates/index.md) - Starter projects
- [Operations Guide](../operations/index.md) - Production deployment

## Sources

- [A2A Specification v0.3](https://a2a-protocol.org/latest/specification/)
- [A2A GitHub](https://github.com/google-a2a/A2A)
- [A2A Python SDK](https://github.com/a2aproject/a2a-python)
