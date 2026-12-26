"""Regression tests for durable store URL dispatch."""

from unittest.mock import patch

import pytest
from structlog.testing import capture_logs

from fastagentic import App


@pytest.mark.parametrize(
    ("url", "connection_type"),
    [
        ("redis://localhost:6379/1", "Connection"),
        ("rediss://localhost:6380/1", "SSLConnection"),
        ("unix:///tmp/redis.sock?db=1", "UnixDomainSocketConnection"),
    ],
)
async def test_redis_store_urls(url, connection_type):
    connection = pytest.importorskip("redis.asyncio.connection")
    pool = connection.ConnectionPool
    app = App(durable_store=url, redis_pool_size=7)

    with patch.object(pool, "from_url", wraps=pool.from_url) as from_url:
        await app._init_durable_store()

    from_url.assert_called_once()
    assert from_url.call_args.args == (url,)
    client = app._durable_store
    try:
        assert client.connection_pool.max_connections == 7
        # Construct a connection without opening a socket or requiring a server.
        conn = client.connection_pool.make_connection()
        assert type(conn) is getattr(connection, connection_type)
        assert conn.db == 1
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("url", "scheme"),
    [
        ("custom+db://user:secret@private-host/db?token=hidden", "custom+db"),
        ("redis:/localhost", "redis"),
        ("invalid-url-with-secret", None),
    ],
)
async def test_unsupported_store_warns_without_logging_url(url, scheme):
    app = App(durable_store=url)
    with capture_logs() as logs:
        await app._init_durable_store()

    assert app._durable_store is None
    assert logs == [
        {
            "event": "Unsupported durable_store URL scheme",
            "log_level": "warning",
            "scheme": scheme,
        }
    ]
