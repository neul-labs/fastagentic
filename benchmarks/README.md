# LangGraph adapter streaming benchmark

This benchmark measures the streaming overhead of FastAgentic's
LangGraphAdapter compared with native LangGraph execution, including
the effects of hooks and optional fast-langgraph acceleration.

## Running the benchmark

From the repository root, install the LangGraph dependencies and
run the benchmark.

```bash
uv sync --frozen --extra langgraph
uv run python benchmarks/langgraph_adapter.py
```

To include the optional fast-langgraph comparison:

```bash
uv pip install fast-langgraph==0.1.15
uv run --no-sync python benchmarks/langgraph_adapter.py
```

The shim comparison is skipped automatically when fast-langgraph
is unavailable.

No LLM, API key or external service is required.

## Methodology

Each graph consists of 3, 10 or 30 sequential asynchronous nodes.
Each node appends an integer to a list.

All execution modes share the same compiled graph for each size
and use `updates` streaming mode.

- **Native** - Direct execution through `graph.astream()`.
- **Adapter** - Execution through `LangGraphAdapter.stream()`.
- **Adapter + Hook** - Adapter execution with a no-op
  `on_node_enter` hook.
- **Adapter + Shim** - Adapter execution after applying
  `fast_langgraph.shim.patch_langgraph()`, when available.

The benchmark verifies that adapter updates match native updates
and that the hook fires once per node before collecting timings.

Each configuration uses 10 warmup runs followed by 1,000 measured
runs. Execution order rotates between the three unpatched modes
to reduce ordering bias.

The shim is applied after completing all unpatched measurements
because it modifies LangGraph behaviour process-wide.

Timing uses `perf_counter_ns()` and includes complete stream
consumption. Graph construction and context creation are excluded.

Per-chunk timings are calculated by dividing total execution time
by the number of node updates. They represent average processing
cost per update within each run.

The benchmark reports the median and inclusive 95th percentile.
Median overhead is calculated relative to native execution for
the same graph size.

## Results

### Environment

| Component | Version / Specification |
|---|---|
| CPU | AMD Ryzen 5 7530U |
| OS | Windows 11 |
| Python | 3.13.17 |
| LangGraph | 1.0.5 |
| FastAgentic | 1.2.2 |
| fast-langgraph | 0.1.15 |
| Measured runs | 1,000 per configuration |

### Streaming performance

| Nodes | Mode | Median (ms) | p95 (ms) | Median/chunk (µs) | p95/chunk (µs) | Median overhead |
|---:|:---|---:|---:|---:|---:|---:|
| 3 | Native | 1.967 | 3.026 | 655.67 | 1008.59 | 0.00% |
| 3 | Adapter | 2.148 | 3.325 | 716.12 | 1108.25 | 9.22% |
| 3 | Adapter + Hook | 2.956 | 4.399 | 985.20 | 1466.33 | 50.26% |
| 3 | Adapter + Shim | 2.117 | 3.312 | 705.55 | 1103.94 | 7.61% |
| 10 | Native | 5.178 | 6.989 | 517.84 | 698.92 | 0.00% |
| 10 | Adapter | 5.718 | 7.752 | 571.85 | 775.22 | 10.43% |
| 10 | Adapter + Hook | 7.717 | 9.970 | 771.69 | 997.00 | 49.02% |
| 10 | Adapter + Shim | 5.693 | 7.810 | 569.25 | 781.05 | 9.93% |
| 30 | Native | 14.656 | 17.808 | 488.52 | 593.58 | 0.00% |
| 30 | Adapter | 16.107 | 19.725 | 536.90 | 657.51 | 9.90% |
| 30 | Adapter + Hook | 21.465 | 25.685 | 715.50 | 856.16 | 46.46% |
| 30 | Adapter + Shim | 16.874 | 21.855 | 562.47 | 728.49 | 15.14% |

## Observations

On this machine, the adapter added 9.22–10.43% median overhead
relative to native execution. With a no-op node entry hook enabled,
total median overhead ranged from 46.46% to 50.26%.

The shim produced slightly lower median execution times than the
unpatched adapter for 3 and 10 nodes, but higher execution time
for 30 nodes. This run showed no consistent speedup across graph
sizes.

These measurements describe a synthetic workload. Results may vary
with hardware, background activity and graph complexity. The shim
measurements run last, which may also affect comparisons.