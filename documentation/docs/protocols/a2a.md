# A2A Integration

FastAgentic can expose its agent endpoints over the [A2A protocol](https://a2a-protocol.org) (version 0.3) so other agents can discover its skills and delegate tasks to it.

## What Exists Today

The A2A module (`fastagentic.protocols.a2a`) provides:

- `configure_a2a(app, *, enabled=True, require_auth=False, protocols=None, public_url=None)` — registers the A2A routes on a FastAgentic `App`.
- An agent card at `GET /.well-known/agent.json`, generated from the `App` and the endpoints decorated with `a2a_skill=...`.
- Task endpoints for creating, polling and cancelling tasks (`/a2a/tasks`), plus `/a2a/agents` and `/a2a/ping`.
- In-memory task storage (`InMemoryTaskStore`) and the `A2ATask` / `TaskStatus` models.

## Setup

Mark an endpoint as an A2A skill with `a2a_skill` and enable A2A on the app:

```python
from fastagentic import App, agent_endpoint
from fastagentic.protocols.a2a import configure_a2a

app = App(title="My Agent")

@agent_endpoint(name="add", a2a_skill="add-numbers")
async def add_numbers(a: int, b: int) -> dict:
    return {"sum": a + b}

app.register(add_numbers)
configure_a2a(app, enabled=True, require_auth=False)
```

When `require_auth=True`, every `/a2a/tasks` request must send `Authorization: Bearer <token>`; the route only checks that the header is present.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/.well-known/agent.json` | Agent card: name, description, version, protocols and skills (from `a2a_skill` endpoints) |
| `POST` | `/a2a/tasks` | Create a task: `{"skill": "...", "input": { ... }}` |
| `GET` | `/a2a/tasks/{task_id}` | Task status; includes `result` when completed or `error` when failed |
| `DELETE` | `/a2a/tasks/{task_id}` | Cancel a task |
| `GET` | `/a2a/agents` | List this app as an agent with its URL and protocols |
| `GET` | `/a2a/ping` | Health check: `{"status": "ok", "version": "0.3", "agent": "..."}` |

## Task Lifecycle

Create a task, poll it until it finishes, and optionally cancel it:

```python
import time
import httpx

base = "http://127.0.0.1:8000"

created = httpx.post(
    f"{base}/a2a/tasks",
    json={"skill": "add-numbers", "input": {"a": 2, "b": 3}},
).json()
task_id = created["task_id"]

for _ in range(30):
    task = httpx.get(f"{base}/a2a/tasks/{task_id}").json()
    if task["status"] in ("completed", "failed", "cancelled"):
        break
    time.sleep(0.1)

print(task)

# Cancel while it is still running
httpx.delete(f"{base}/a2a/tasks/{task_id}")
```

A task moves through `pending`, `running`, `completed` / `failed` / `cancelled`. Creating a task whose skill is unknown returns `404`; an `input` that is not a JSON object or a missing/too-long `skill` returns `400`.

## Roadmap

These parts are not in the package yet (importing or calling them will fail):

- Client-side helpers: `A2AClient`, `AgentRegistry`, `ExternalAgent`
- Parts and card configuration: `AgentCardConfig`, `TextPart`, `DataPart`, `FilePart`, `PushConfig`
- Extra transports and security helpers: `configure_a2a_grpc`, `configure_a2a_security`, `sign_agent_card`
- Agent card endpoint under `/a2a/agent-card` (the card is served at `/.well-known/agent.json`)
- Task streaming endpoints
