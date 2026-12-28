# A2A Integration

FastAgentic exposes HTTP routes for discovering an agent and delegating tasks to registered skills. The task store is in memory, so task state does not survive a process restart and is not shared across workers.

## Create and poll a task

The following self-contained example uses HTTPX's in-process ASGI transport. Install `fastagentic` and `httpx` before running it.

```python
import asyncio

import httpx

from fastagentic import App
from fastagentic.decorators import agent_endpoint
from fastagentic.protocols.a2a import configure_a2a


@agent_endpoint(path="/greet", a2a_skill="greet")
async def greet(name: str) -> dict:
    return {"message": f"Hello, {name}!"}


async def main() -> None:
    app = App(title="Greeting Agent")
    configure_a2a(app)
    transport = httpx.ASGITransport(app=app.fastapi)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        response = await client.post(
            "/a2a/tasks", json={"skill": "greet", "input": {"name": "Ada"}}
        )
        response.raise_for_status()
        task_id = response.json()["task_id"]
        for _ in range(100):
            response = await client.get(f"/a2a/tasks/{task_id}")
            response.raise_for_status()
            task = response.json()
            if task["status"] in {"completed", "failed", "cancelled"}:
                print(task)
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("Task did not complete")


if __name__ == "__main__":
    asyncio.run(main())
```

Input keys are passed as keyword arguments to the skill function. Task status can be `pending`, `running`, `completed`, `failed`, or `cancelled`. The response includes `result` on completion and `error` on failure.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/.well-known/agent.json` | Agent card provided by `App` when A2A is enabled |
| POST | `/a2a/tasks` | Create a task for a registered skill |
| GET | `/a2a/tasks/{task_id}` | Retrieve task status and result |
| DELETE | `/a2a/tasks/{task_id}` | Request cancellation |
| GET | `/a2a/agents` | Describe the current agent |
| GET | `/a2a/ping` | Check the A2A endpoint |

Call `configure_a2a(app, enabled=True, require_auth=False, protocols=None, public_url=None)` to register the task and discovery routes. `public_url` controls the URL advertised by `/a2a/agents`. With `require_auth=True`, the task creation route checks for a `Bearer ` authorization header; it does not validate the token, and the other A2A routes do not use this check. Apply appropriate authentication and authorization externally before exposing these routes.

## Roadmap

The following capabilities described in earlier versions of this page are not implemented by the current A2A module: an external agent client or registry, typed message parts, push notifications, gRPC transport, agent-card signing, and the documented A2A security configuration. They should not be treated as available APIs.
