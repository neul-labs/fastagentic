"""/ready must recognise both kinds of durable store (issue #43)."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from fastagentic import App


@pytest.mark.parametrize(
    ("url", "attribute"),
    [
        ("postgresql://localhost/db", "_db_engine"),
        ("redis://localhost:6379", "_durable_store"),
    ],
)
def test_ready_with_initialised_store(url: str, attribute: str) -> None:
    app = App(title="test", durable_store=url)
    setattr(app, attribute, object())

    assert TestClient(app.fastapi).get("/ready").json()["ready"] is True


def test_not_ready_without_initialised_store() -> None:
    app = App(title="test", durable_store="postgresql://localhost/db")

    assert TestClient(app.fastapi).get("/ready").json()["ready"] is False


def test_shutdown_disposes_postgres_engine() -> None:
    app = App(title="test")
    engine = AsyncMock()

    with TestClient(app.fastapi):
        app._db_engine = engine

    engine.dispose.assert_awaited_once()
