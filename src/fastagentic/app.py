"""FastAgentic App - The core application container."""

from __future__ import annotations

import asyncio
import inspect
import os
import time
import uuid
import warnings
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from fastagentic.context import AgentContext, RunContext, UserInfo
from fastagentic.decorators import get_endpoints, get_prompts, get_resources, get_tools
from fastagentic.hooks.base import HookContext, HookResult, get_registered_hooks
from fastagentic.hooks.dispatch import (
    FRAMEWORK_EVENTS,
    HookRejectedError,
    dispatch_hook,
    hook_context_for,
    overridden_events,
    warn_undispatched,
)
from fastagentic.reliability.circuit_breaker import CircuitOpenError
from fastagentic.reliability.retry import RetryExhausted
from fastagentic.reliability.timeout import TimeoutExceeded

if TYPE_CHECKING:
    from fastagentic.hooks.base import Hook
    from fastagentic.memory import MemoryProvider

logger = structlog.get_logger()


class AppConfig(BaseModel):
    """Configuration for the FastAgentic App."""

    title: str = "FastAgentic App"
    version: str = "1.0.0"
    description: str = ""

    # Auth
    oidc_issuer: str | None = None
    oidc_audience: str | None = None

    # Telemetry
    telemetry: bool = False

    # Durability
    durable_store: str | None = None

    # MCP
    mcp_enabled: bool = True
    mcp_path_prefix: str = "/mcp"

    # A2A
    a2a_enabled: bool = True

    # Concurrency
    max_concurrent: int | None = None

    # Cluster identification
    instance_id: str | None = None

    # Connection pools
    redis_pool_size: int = 10
    redis_pool_timeout: float = 5.0
    db_pool_size: int = 5
    db_max_overflow: int = 10


class App:
    """The main FastAgentic application container.

    App manages the lifecycle of your agent application, including:
    - ASGI server configuration
    - MCP and A2A protocol exposure
    - Hook registration and execution
    - Memory provider configuration
    - Durable run management

    Example:
        from fastagentic import App

        app = App(
            title="Support Triage",
            version="1.0.0",
            oidc_issuer="https://auth.example.com",
            durable_store="redis://localhost:6379",
        )
    """

    def __init__(
        self,
        title: str = "FastAgentic App",
        version: str = "1.0.0",
        description: str = "",
        *,
        oidc_issuer: str | None = None,
        oidc_audience: str | None = None,
        telemetry: bool = False,
        durable_store: str | None = None,
        mcp_enabled: bool = True,
        mcp_path_prefix: str = "/mcp",
        a2a_enabled: bool = True,
        hooks: Sequence[Hook] | None = None,
        memory: MemoryProvider | None = None,
        session_memory: MemoryProvider | None = None,
        max_concurrent: int | None = None,
        instance_id: str | None = None,
        redis_pool_size: int | None = None,
        db_pool_size: int | None = None,
    ) -> None:
        # Get pool config from environment if not specified
        _redis_pool = redis_pool_size or int(os.environ.get("FASTAGENTIC_REDIS_POOL_SIZE", "10"))
        _db_pool = db_pool_size or int(os.environ.get("FASTAGENTIC_DB_POOL_SIZE", "5"))
        _db_overflow = int(os.environ.get("FASTAGENTIC_DB_MAX_OVERFLOW", "10"))
        _max_concurrent = max_concurrent or (
            int(mc) if (mc := os.environ.get("FASTAGENTIC_MAX_CONCURRENT")) else None
        )
        _instance_id = instance_id or os.environ.get("FASTAGENTIC_INSTANCE_ID")

        self.config = AppConfig(
            title=title,
            version=version,
            description=description,
            oidc_issuer=oidc_issuer,
            oidc_audience=oidc_audience,
            telemetry=telemetry,
            durable_store=durable_store,
            mcp_enabled=mcp_enabled,
            mcp_path_prefix=mcp_path_prefix,
            a2a_enabled=a2a_enabled,
            max_concurrent=_max_concurrent,
            instance_id=_instance_id,
            redis_pool_size=_redis_pool,
            db_pool_size=_db_pool,
            db_max_overflow=_db_overflow,
        )

        self._hooks: list[Hook] = []
        for h in hooks or []:
            self.add_hook(h)
        self._memory = memory
        self._session_memory = session_memory
        self._durable_store: Any = None  # Will be initialized on startup
        self._instance_id = _instance_id or self._generate_instance_id()
        self._shutdown_event = asyncio.Event()

        # Create the FastAPI app with lifespan
        self._fastapi = FastAPI(
            title=title,
            version=version,
            description=description,
            lifespan=self._lifespan,
        )

        # Add middleware
        self._configure_middleware()

        # Register built-in routes
        self._register_health_routes()
        self._register_mcp_routes()
        self._register_a2a_routes()

    def _generate_instance_id(self) -> str:
        """Generate a unique instance ID."""
        import socket

        hostname = socket.gethostname()
        pid = os.getpid()
        return f"{hostname}-{pid}"

    def _configure_middleware(self) -> None:
        """Configure production middleware."""
        # Add concurrency limit middleware if configured
        if self.config.max_concurrent:
            from fastagentic.server.middleware import ConcurrencyLimitMiddleware

            self._fastapi.add_middleware(
                ConcurrencyLimitMiddleware,
                max_concurrent=self.config.max_concurrent,
            )
            logger.info(
                "Concurrency limit enabled",
                max_concurrent=self.config.max_concurrent,
            )

        # Add instance metrics middleware
        from fastagentic.server.middleware import InstanceMetricsMiddleware

        self._fastapi.add_middleware(
            InstanceMetricsMiddleware,
            instance_id=self._instance_id,
        )

    @property
    def instance_id(self) -> str:
        """Get the instance ID for this app instance."""
        return self._instance_id

    @property
    def fastapi(self) -> FastAPI:
        """Get the underlying FastAPI application."""
        return self._fastapi

    @property
    def memory(self) -> MemoryProvider | None:
        """Get the configured memory provider."""
        return self._memory

    @property
    def session_memory(self) -> MemoryProvider | None:
        """Get the configured session memory provider."""
        return self._session_memory

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI) -> AsyncIterator[None]:
        """Manage application lifespan events."""
        logger.info("Starting FastAgentic application", title=self.config.title)

        # Initialize durable store if configured
        if self.config.durable_store:
            await self._init_durable_store()

        # Initialize hooks
        for hook in self._hooks:
            if hasattr(hook, "on_startup"):
                await hook.on_startup(self)

        # Register decorated endpoints
        self._register_agent_endpoints()

        yield

        # Cleanup
        logger.info("Shutting down FastAgentic application")
        self._shutdown_event.set()
        for hook in self._hooks:
            if hasattr(hook, "on_shutdown"):
                await hook.on_shutdown(self)

        if self._durable_store:
            await self._close_durable_store()

    async def _init_durable_store(self) -> None:
        """Initialize the durable store connection with pooling."""
        store_url = self.config.durable_store
        if not store_url:
            return

        if store_url.startswith("redis://"):
            try:
                import redis.asyncio as redis
                from redis.asyncio.connection import ConnectionPool

                # Create connection pool with configured settings
                pool = ConnectionPool.from_url(
                    store_url,
                    max_connections=self.config.redis_pool_size,
                    socket_timeout=self.config.redis_pool_timeout,
                    socket_connect_timeout=self.config.redis_pool_timeout,
                    retry_on_timeout=True,
                )
                self._durable_store = redis.Redis(connection_pool=pool)
                logger.info(
                    "Connected to Redis durable store",
                    pool_size=self.config.redis_pool_size,
                    instance_id=self._instance_id,
                )
            except ImportError:
                logger.warning("Redis not installed, durable runs disabled")
        elif store_url.startswith("postgres://") or store_url.startswith("postgresql://"):
            try:
                from sqlalchemy.ext.asyncio import create_async_engine

                # Create async engine with pool configuration
                self._db_engine = create_async_engine(
                    store_url.replace("postgres://", "postgresql+asyncpg://").replace(
                        "postgresql://", "postgresql+asyncpg://"
                    ),
                    pool_size=self.config.db_pool_size,
                    max_overflow=self.config.db_max_overflow,
                    pool_timeout=30.0,
                    pool_recycle=1800,
                    pool_pre_ping=True,
                )
                logger.info(
                    "Connected to PostgreSQL durable store",
                    pool_size=self.config.db_pool_size,
                    max_overflow=self.config.db_max_overflow,
                    instance_id=self._instance_id,
                )
            except ImportError:
                logger.warning("SQLAlchemy/asyncpg not installed, PostgreSQL disabled")

    async def _close_durable_store(self) -> None:
        """Close the durable store connection."""
        if self._durable_store:
            await self._durable_store.close()
        if hasattr(self, "_db_engine") and self._db_engine:
            await self._db_engine.dispose()

    def _register_health_routes(self) -> None:
        """Register health check endpoints."""

        @self._fastapi.get("/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "healthy",
                "version": self.config.version,
                "title": self.config.title,
                "instance_id": self._instance_id,
            }

        @self._fastapi.get("/ready")
        async def ready() -> dict[str, Any]:
            # Check dependencies
            checks = {"app": True}
            if self.config.durable_store:
                checks["durable_store"] = self._durable_store is not None
            return {
                "ready": all(checks.values()),
                "checks": checks,
                "instance_id": self._instance_id,
            }

        @self._fastapi.get("/metrics")
        async def metrics() -> dict[str, Any]:
            """Return instance metrics for monitoring."""
            metrics_data = {
                "instance_id": self._instance_id,
                "version": self.config.version,
                "config": {
                    "max_concurrent": self.config.max_concurrent,
                    "redis_pool_size": self.config.redis_pool_size,
                    "db_pool_size": self.config.db_pool_size,
                },
            }

            # Include middleware metrics if available
            for middleware in self._fastapi.middleware_stack.app.__dict__.get("_middleware", []):
                if hasattr(middleware, "get_metrics"):
                    metrics_data["middleware"] = middleware.get_metrics()

            return metrics_data

    def _register_mcp_routes(self) -> None:
        """Register MCP protocol routes."""
        if not self.config.mcp_enabled:
            return

        prefix = self.config.mcp_path_prefix

        @self._fastapi.get(f"{prefix}/schema")
        async def mcp_schema() -> dict[str, Any]:
            """Return MCP schema with tools, resources, and prompts."""
            tools = get_tools()
            resources = get_resources()
            prompts = get_prompts()

            return {
                "protocolVersion": "2025-11-25",
                "capabilities": {
                    "tools": len(tools) > 0,
                    "resources": len(resources) > 0,
                    "prompts": len(prompts) > 0,
                },
                "tools": [
                    {
                        "name": defn.name,
                        "description": defn.description,
                        "inputSchema": defn.parameters,
                    }
                    for defn, _ in tools.values()
                ],
                "resources": [
                    {
                        "name": defn.name,
                        "uri": defn.uri,
                        "description": defn.description,
                        "mimeType": defn.mime_type,
                    }
                    for defn, _ in resources.values()
                ],
                "prompts": [
                    {
                        "name": defn.name,
                        "description": defn.description,
                        "arguments": defn.arguments,
                    }
                    for defn, _ in prompts.values()
                ],
            }

        @self._fastapi.get(f"{prefix}/health")
        async def mcp_health() -> dict[str, str]:
            return {"status": "ok"}

    def _register_a2a_routes(self) -> None:
        """Register A2A protocol routes."""
        if not self.config.a2a_enabled:
            return

        # agent-card.json is the A2A v0.3 location; agent.json is kept for
        # clients that still use the pre-0.3 path.
        @self._fastapi.get("/.well-known/agent.json")
        @self._fastapi.get("/.well-known/agent-card.json")
        async def agent_card() -> dict[str, Any]:
            """Return the A2A Agent Card."""
            endpoints = get_endpoints()

            skills = []
            for path, (defn, _) in endpoints.items():
                if defn.a2a_skill:
                    skills.append(
                        {
                            "name": defn.a2a_skill,
                            "description": defn.description,
                            "endpoint": path,
                            "inputSchema": (
                                defn.input_model.model_json_schema() if defn.input_model else {}
                            ),
                            "outputSchema": (
                                defn.output_model.model_json_schema() if defn.output_model else {}
                            ),
                        }
                    )

            return {
                "name": self.config.title,
                "description": self.config.description,
                "version": self.config.version,
                "protocols": ["a2a/v0.3"],
                "skills": skills,
                "security": (
                    {"type": "oidc", "issuer": self.config.oidc_issuer}
                    if self.config.oidc_issuer
                    else {}
                ),
            }

    def _register_agent_endpoints(self) -> None:
        """Register all decorated agent endpoints as FastAPI routes."""
        endpoints = get_endpoints()

        for path, (defn, func) in endpoints.items():
            self._create_endpoint_route(path, defn, func)

    def _create_endpoint_route(
        self,
        path: str,
        defn: Any,
        func: Callable[..., Any],
    ) -> None:
        """Create a FastAPI route for an agent endpoint."""
        runnable = getattr(func, "_fastagentic_runnable", None)
        self._warn_framework_hooks(path, runnable)

        if defn.stream:
            _func = func
            _runnable = runnable
            _defn = defn

            # Streaming endpoint returns SSE
            async def stream_endpoint(
                request: Request,
                body: defn.input_model if defn.input_model else dict,  # type: ignore
            ) -> Response:
                run_id = str(uuid.uuid4())
                ctx = self._create_context(run_id, path, request)
                hctx = hook_context_for(ctx, request=body)

                try:
                    await self.dispatch_hook("on_request", hctx)
                except HookRejectedError as e:
                    return self._rejected_response(e)
                _body = hctx.request

                async def event_generator() -> AsyncIterator[dict[str, Any]]:
                    async def _run_stream() -> AsyncIterator[dict[str, Any]]:
                        if _runnable and hasattr(_runnable, "stream"):
                            async for event in _runnable.stream(_body, ctx):
                                yield {"event": event.type.value, "data": event.model_dump_json()}
                        else:
                            # Run the function directly
                            result = await _func(_body, ctx=ctx)
                            hctx.response = result
                            await self.dispatch_hook("on_response", hctx)
                            result = hctx.response
                            yield {
                                "event": "done",
                                "data": (
                                    result.model_dump_json()
                                    if hasattr(result, "model_dump_json")
                                    else str(result)
                                ),
                            }

                    async def _iter_with_timeout() -> AsyncIterator[dict[str, Any]]:
                        stream_iter = _run_stream().__aiter__()
                        if _defn.timeout is None:
                            async for item in stream_iter:
                                yield item
                            return
                        deadline = time.monotonic() + _defn.timeout.total_seconds
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise TimeoutExceeded(
                                    f"Operation timed out after {_defn.timeout.total_ms}ms",
                                    timeout_ms=_defn.timeout.total_ms,
                                )
                            try:
                                item = await asyncio.wait_for(
                                    stream_iter.__anext__(), timeout=remaining
                                )
                            except StopAsyncIteration:
                                break
                            except asyncio.TimeoutError as exc:
                                raise TimeoutExceeded(
                                    f"Operation timed out after {_defn.timeout.total_ms}ms",
                                    timeout_ms=_defn.timeout.total_ms,
                                ) from exc
                            yield item

                    try:
                        # Streaming endpoints apply circuit breaker (outer) and
                        # timeout (inner), never retry (retrying a partial stream
                        # would duplicate events).
                        cb = _defn.circuit_breaker
                        if cb is not None:
                            async with cb._lock:
                                if not cb._can_attempt():
                                    raise CircuitOpenError(
                                        "Circuit is open",
                                        reset_time=cb._last_failure_time,
                                    )
                                if cb._state.value == "open":
                                    from fastagentic.reliability.circuit_breaker import CircuitState

                                    cb._state = CircuitState.HALF_OPEN
                                    cb._half_open_successes = 0
                        try:
                            async for item in _iter_with_timeout():
                                yield item
                        except Exception:
                            if cb is not None:
                                async with cb._lock:
                                    now = time.time()
                                    cb._failures.append(now)
                                    cb._last_failure_time = now
                                    if cb._state.value == "half_open" or cb._should_open():
                                        from fastagentic.reliability.circuit_breaker import (
                                            CircuitState,
                                        )

                                        cb._state = CircuitState.OPEN
                            raise
                        else:
                            if cb is not None:
                                async with cb._lock:
                                    if cb._state.value == "half_open":
                                        cb._half_open_successes += 1
                                        if cb._should_close():
                                            from fastagentic.reliability.circuit_breaker import (
                                                CircuitState,
                                            )

                                            cb._state = CircuitState.CLOSED
                                            cb._failures.clear()
                    except HookRejectedError as e:
                        yield {
                            "event": "error",
                            "data": f"Rejected by hook ({e.event}): {e.reason}",
                        }
                    except (TimeoutExceeded, CircuitOpenError) as e:
                        hctx.error = e
                        try:
                            await self.dispatch_hook("on_error", hctx)
                        except Exception:
                            logger.exception("on_error hook failed")
                        yield {"event": "error", "data": str(e)}
                    except Exception as e:
                        logger.exception("Error in stream endpoint", error=str(e))
                        hctx.error = e
                        try:
                            await self.dispatch_hook("on_error", hctx)
                        except Exception:
                            logger.exception("on_error hook failed")
                        yield {"event": "error", "data": "Internal server error"}

                return EventSourceResponse(event_generator())

            self._add_endpoint_route(path, defn, stream_endpoint)
        else:
            _func = func
            _runnable = runnable
            _defn = defn

            # Non-streaming endpoint returns JSON
            async def invoke_endpoint(
                request: Request,
                body: defn.input_model if defn.input_model else dict,  # type: ignore
            ) -> Response:
                run_id = str(uuid.uuid4())
                ctx = self._create_context(run_id, path, request)
                hctx = hook_context_for(ctx, request=body)

                async def _call_once() -> Any:
                    if _runnable and hasattr(_runnable, "invoke"):
                        return await _runnable.invoke(hctx.request, ctx)
                    return await _func(hctx.request, ctx=ctx)

                async def _call_with_timeout() -> Any:
                    if _defn.timeout is not None:
                        return await _defn.timeout.execute(_call_once)
                    return await _call_once()

                async def _on_retry_cb(attempt: int, err: Exception, delay: float) -> None:
                    hctx.retry_count = attempt
                    hctx.error = err
                    hctx.metadata["next_delay_ms"] = int(delay * 1000)
                    await self.dispatch_hook("on_retry", hctx)

                async def _call_with_retry() -> Any:
                    if _defn.retry is not None:
                        return await _defn.retry.execute(_call_with_timeout, on_retry=_on_retry_cb)
                    return await _call_with_timeout()

                try:
                    await self.dispatch_hook("on_request", hctx)
                    # Reliability wrapping order: circuit breaker (outer) ->
                    # retry (middle) -> timeout per attempt (inner).
                    if _defn.circuit_breaker is not None:
                        result = await _defn.circuit_breaker.execute(_call_with_retry)
                    else:
                        result = await _call_with_retry()

                    hctx.response = result
                    await self.dispatch_hook("on_response", hctx)
                    result = hctx.response

                    if hasattr(result, "model_dump"):
                        return JSONResponse(content=result.model_dump())
                    return JSONResponse(content={"result": result})
                except HookRejectedError as e:
                    return self._rejected_response(e)
                except TimeoutExceeded as e:
                    hctx.error = e
                    try:
                        await self.dispatch_hook("on_error", hctx)
                    except Exception:
                        logger.exception("on_error hook failed")
                    return JSONResponse(
                        status_code=504,
                        content={"error": str(e), "type": "timeout_exceeded"},
                    )
                except CircuitOpenError as e:
                    hctx.error = e
                    try:
                        await self.dispatch_hook("on_error", hctx)
                    except Exception:
                        logger.exception("on_error hook failed")
                    return JSONResponse(
                        status_code=503,
                        content={"error": str(e), "type": "circuit_open"},
                    )
                except RetryExhausted as e:
                    hctx.error = e
                    try:
                        await self.dispatch_hook("on_error", hctx)
                    except Exception:
                        logger.exception("on_error hook failed")
                    return JSONResponse(
                        status_code=502,
                        content={"error": str(e), "type": "retry_exhausted"},
                    )
                except Exception as e:
                    logger.exception("Error in endpoint", error=str(e))
                    hctx.error = e
                    try:
                        await self.dispatch_hook("on_error", hctx)
                    except Exception:
                        logger.exception("on_error hook failed")
                    return JSONResponse(
                        status_code=500,
                        content={"error": "Internal server error"},
                    )

            self._add_endpoint_route(path, defn, invoke_endpoint)

    def _add_endpoint_route(self, path: str, defn: Any, endpoint: Callable[..., Any]) -> None:
        """Register an endpoint route with a resolved request body type.

        This module uses ``from __future__ import annotations``, so the body
        annotation is a string FastAPI cannot resolve, and it would read the
        body as a missing query parameter. Set the real type before
        registering the route.
        """
        endpoint.__annotations__["body"] = defn.input_model if defn.input_model else dict
        self._fastapi.post(path, name=defn.name)(endpoint)

    @staticmethod
    def _rejected_response(error: HookRejectedError) -> JSONResponse:
        """Build the HTTP response for an action a hook rejected."""
        return JSONResponse(
            status_code=403,
            content={
                "error": "Rejected by hook",
                "event": error.event,
                "message": error.reason,
            },
        )

    def _warn_framework_hooks(self, path: str, runnable: Any) -> None:
        """Warn when LLM or node hooks cannot run for an endpoint's runnable.

        ``on_llm_*`` and ``on_node_*`` need a hook point inside the agent
        framework. Adapters that provide one set
        ``dispatches_framework_hooks = True``.
        """
        if runnable is not None and getattr(runnable, "dispatches_framework_hooks", False):
            return
        events: set[str] = set()
        for h in self._hooks:
            events |= overridden_events(h) & FRAMEWORK_EVENTS
        events |= {e for e in FRAMEWORK_EVENTS if get_registered_hooks(e)}
        if not events:
            return
        kind = type(runnable).__name__ if runnable is not None else "a plain function"
        message = (
            f"Endpoint {path} is served by {kind}, which does not dispatch "
            f"{', '.join(sorted(events))}. Those hooks will not run for it. "
            "Use the LangChain or LangGraph adapter, or wrap LLM calls in "
            "fastagentic.hooks.dispatch_llm_call(...)."
        )
        logger.warning("framework_hooks_not_dispatched", endpoint=path, events=sorted(events))
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    def _create_context(
        self,
        run_id: str,
        endpoint: str,
        request: Request,
    ) -> AgentContext:
        """Create an AgentContext for a request."""
        # Extract user from Authorization header
        user = self._extract_user_from_request(request)

        # Enforce authentication if OIDC is configured
        if self.config.oidc_issuer and user is None:
            from fastapi import HTTPException

            raise HTTPException(
                status_code=401,
                detail="Authentication required",
                headers={"WWW-Authenticate": f'Bearer realm="{self.config.title}"'},
            )

        run_ctx = RunContext(
            run_id=run_id,
            endpoint=endpoint,
            user=user,
        )

        return AgentContext(
            run=run_ctx,
            app=self,
            request=request,
        )

    def _extract_user_from_request(self, request: Request) -> UserInfo | None:
        """Extract user information from Authorization header.

        Supports Bearer token authentication. Override this method
        to implement custom auth logic (e.g., JWT validation).

        Args:
            request: The incoming request

        Returns:
            UserInfo if authenticated, None otherwise
        """
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return None

        # Support Bearer token format
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]  # Remove "Bearer " prefix
            if token:
                # Store a truncated hash for identification, not the raw token
                import hashlib

                token_hash = hashlib.sha256(token.encode()).hexdigest()[:16]
                return UserInfo(
                    id=token_hash,
                    token=token,
                )

        return None

    @property
    def hooks(self) -> list[Hook]:
        """The Hook instances registered on this app, in dispatch order."""
        return list(self._hooks)

    def add_hook(self, hook: Hook) -> None:
        """Add a hook to the application.

        Warns loudly if the hook implements an event that FastAgentic does
        not dispatch, so a guardrail never fails open in silence.
        """
        warn_undispatched(overridden_events(hook), source=type(hook).__name__)
        self._hooks.append(hook)

    async def dispatch_hook(self, event: str, ctx: HookContext) -> HookResult:
        """Run this app's hooks (and ``@hook`` functions) for ``event``.

        Raises:
            HookRejectedError: A hook rejected the action.
        """
        return await dispatch_hook(event, ctx, self._hooks)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        ctx: AgentContext | None = None,
        run_id: str | None = None,
        endpoint: str = "",
    ) -> Any:
        """Call a registered ``@tool`` between the tool hooks.

        Runs ``on_tool_call`` first. If a hook rejects (or skips) the call,
        the tool does not run and :class:`HookRejectedError` is raised. A
        ``MODIFY`` result replaces the arguments. After the tool returns,
        ``on_tool_result`` runs and may replace or reject the result.

        Raises:
            KeyError: No tool with that name is registered.
            HookRejectedError: A hook rejected the call or its result.
        """
        tools = get_tools()
        if name not in tools:
            raise KeyError(name)
        _defn, func = tools[name]

        hctx = hook_context_for(
            ctx,
            run_id=run_id or str(uuid.uuid4()),
            endpoint=endpoint,
            tool_name=name,
            tool_input=dict(arguments or {}),
        )
        await self.dispatch_hook("on_tool_call", hctx)

        tool_args = hctx.tool_input if isinstance(hctx.tool_input, dict) else {}
        try:
            result = func(**tool_args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as e:
            hctx.error = e
            await self.dispatch_hook("on_error", hctx)
            raise

        hctx.tool_output = result
        await self.dispatch_hook("on_tool_result", hctx)
        return hctx.tool_output

    # FastAPI method proxies for convenience
    def get(self, path: str, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Proxy to FastAPI.get()."""
        return self._fastapi.get(path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Proxy to FastAPI.post()."""
        return self._fastapi.post(path, **kwargs)

    def put(self, path: str, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Proxy to FastAPI.put()."""
        return self._fastapi.put(path, **kwargs)

    def delete(
        self, path: str, **kwargs: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Proxy to FastAPI.delete()."""
        return self._fastapi.delete(path, **kwargs)
