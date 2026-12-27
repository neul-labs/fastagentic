"""The A2A agent card is served on the 0.3 well-known path and the legacy one."""

from fastapi.testclient import TestClient

from fastagentic import App


def test_agent_card_on_both_paths():
    app = App(title="Card App")
    client = TestClient(app.fastapi)
    new = client.get("/.well-known/agent-card.json")
    old = client.get("/.well-known/agent.json")
    assert new.status_code == 200
    assert old.status_code == 200
    assert new.json() == old.json()
