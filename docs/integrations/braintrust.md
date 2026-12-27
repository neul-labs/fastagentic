# Braintrust Integration (Planned)

[Braintrust](https://braintrust.dev) provides experiment tracking, scoring, and
evaluation for AI applications. A built-in Braintrust integration is
**planned** but **not implemented** in the current FastAgentic package.

There is no `fastagentic.integrations.braintrust` module yet. To evaluate your
agents today, use the generic hook API (`fastagentic.hooks`) to record runs in
your own code, or follow the [Langfuse integration](langfuse.md) if you need a
shipped tracing integration.

## Planned Capabilities

- Experimental run tracking and dataset scoring through a Braintrust hook.
- LLM-judge evaluation helpers.
- Trace export from FastAgentic hooks.

Watch the project issue tracker for the implementation issue before writing
code against these names.
