# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `LangGraphAdapter` now supports `stream_mode="messages"` (including content-block lists and `tool_call_chunks`) and multi-mode lists such as `["messages", "updates"]` (#68).
- `run_opaque(..., use_cache=False)` always runs the agent, and `hooks=` / `policy_fingerprint=` feed the cache key.
- `App.call_tool`, used by MCP HTTP and stdio tool calls, and `dispatch_llm_call` for custom LLM calls.
- `CostTracker.from_litellm()` builds a tracker from `litellm.model_cost`, the price table in the installed LiteLLM package, so per-token prices come from the same table the LiteLLM integration already reads.

### Changed

- `run_opaque` reuses a cached result only when the agent, its arguments, the registered hooks and the optional policy fingerprint all match.
- Request, response, error, tool, LLM, node and checkpoint hooks are now dispatched; a hook rejection stops the action (HTTP 403 for agent endpoints).
- `CheckpointManager` continues the sequence after checkpoints already stored for a run.
- The `pydanticai` extra now requires `pydantic-ai>=1.32` (was `>=0.0.30`); users pinned to an older release will need to upgrade.
- PydanticAI `stream()` now emits TOKEN events as deltas (`stream_text(delta=True)`); previously each event carried the full text so far.
- PydanticAI `stream_with_tools()` now uses `run_stream_events()`, and the tool-complete checkpoint waits until every parallel tool call has returned.

### Fixed

- Checkpointed PydanticAI message history now restores as `ModelMessage` objects on resume, instead of plain role/content dicts (#39).
- `LangGraphAdapter` "updates" streaming now reports interrupts as a `MESSAGE` event and no longer checkpoints nodes that return `None` (#29).
- `/ready` reports an initialized PostgreSQL durable store as ready, and its engine is now disposed on shutdown (#43).
- `RateLimit` now evicts idle/expired request and token buckets (including via a periodic sweep every 1,000 calls) and uses `time.monotonic()` instead of `time.time()` (#57).
- The PydanticAI adapter examples now use `output_type` and `result.output` (#66).
- MCP tools resolve postponed annotations per input and validate nested Pydantic model arguments against the advertised schema (#41).
- A2A discovery advertises the request base URL or the configured `public_url` when deployed behind a proxy (#78).

- A2A task, checkpoint and Redis memory timestamps are now timezone-aware UTC, so `created_at` and `updated_at` both carry `+00:00` (#50).

- MCP HTTP resource reads now support synchronous handlers without returning HTTP 500 (#51).
- `CostTracker.get_pricing` prices a versioned id by the longest known model name it starts with, so `gpt-4o-mini-2024-07-18` is no longer charged as `gpt-4o`, and a partial name such as `gpt` no longer matches any model (#55).
- `LangGraphAdapter.stream_events()` filters out internal graph markers and nested chains, and includes the source node on token and tool events (#33).
- Token and tool streaming on the CrewAI events bus.
- CrewAI token counts now contribute to the run's usage totals, including streaming calls (#40).
- S3 checkpoint deletion now removes only the targeted checkpoint.
- MCP setup commands and docs.
- Redis durable stores now accept TLS (`rediss://`) and Unix socket (`unix://`) URLs. Unsupported URL schemes produce a warning (#44).
- Helm runtime chart rendering and health probes.
- Export `VariableType` from `fastagentic.prompts` and `InMemoryWorkerRegistry` from `fastagentic.cluster`, and correct related documentation imports.

## [1.2.2] - 2026-05-06

### Fixed

- Release workflow triggering; no library changes.

## [1.2.1] - 2026-05-06

### Fixed

- Release workflow attestation and tag creation; no library changes.

## [1.2.0] - 2026-05-06

### Added

- `run_opaque`: wrap any agent with checkpointing and resume by `run_id`, with no code changes to the agent.
- Helm chart for the runtime (`charts/runtime`).

### Changed

- Expanded framework adapters: PydanticAI, LangChain, CrewAI, AutoGen, DSPy, LlamaIndex and Semantic Kernel.
- CLI, MCP and A2A protocol support, circuit breaker, rate limiting, budget and PII detection improvements.
- Development status is now Beta.

## [1.0.2] - 2026-01-07

### Changed

- CI and release workflow updates; no library changes.

## [1.0.1] - 2026-01-07

### Changed

- Documentation and release workflow updates; no library changes.

## [1.0.0] - 2026-01-07

### Added

- First release: a deployment layer that wraps PydanticAI, LangGraph, CrewAI and LangChain agents as production APIs.
- Checkpointing, observability, cost control (token budgets, rate limits, circuit breakers), OAuth/RBAC and PII detection.
- MCP and A2A protocol support, a CLI and deployment examples.

[Unreleased]: https://github.com/neul-labs/fastagentic/compare/v1.2.2...HEAD
[1.2.2]: https://github.com/neul-labs/fastagentic/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/neul-labs/fastagentic/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/neul-labs/fastagentic/compare/v1.0.2...v1.2.0
[1.0.2]: https://github.com/neul-labs/fastagentic/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/neul-labs/fastagentic/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/neul-labs/fastagentic/releases/tag/v1.0.0
