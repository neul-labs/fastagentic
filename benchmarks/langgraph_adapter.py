import asyncio
import platform
from collections.abc import AsyncIterator
from contextlib import redirect_stdout
from importlib.metadata import version
from importlib.util import find_spec
from statistics import median, quantiles
from time import perf_counter_ns
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict

from fastagentic import App
from fastagentic.adapters import LangGraphAdapter
from fastagentic.context import AgentContext, RunContext
from fastagentic.hooks import Hook, HookContext, HookResult
from fastagentic.types import StreamEvent, StreamEventType


class State(TypedDict):
    steps: list[int]


class NodeEnterHook(Hook):
    def __init__(self) -> None:
        self.nodes: list[str | None] = []

    async def on_node_enter(self, ctx: HookContext) -> HookResult:
        self.nodes.append(ctx.node_name)
        return HookResult.proceed()


class NoOpHook(Hook):
    async def on_node_enter(self, ctx: HookContext) -> HookResult:
        return HookResult.proceed()


async def append_step(state: State) -> State:
    return {"steps": [*state["steps"], len(state["steps"]) + 1]}


def build_graph(size: int) -> CompiledStateGraph[State, None, State, State]:
    """Build a linear graph with one update per node."""
    builder = StateGraph(State)
    previous = START

    for i in range(size):
        name = f"node_{i}"
        builder.add_node(name, append_step)
        builder.add_edge(previous, name)
        previous = name

    builder.add_edge(previous, END)

    return builder.compile().with_config({"recursion_limit": 50})


async def measure(stream: AsyncIterator[Any]) -> float:
    last = None
    start = perf_counter_ns()

    async for event in stream:
        last = event

    elapsed = perf_counter_ns() - start

    if isinstance(last, StreamEvent) and last.type == StreamEventType.ERROR:
        raise RuntimeError(last.data["error"])

    return elapsed / 1_000_000


async def main() -> None:
    app = App()
    hooked_app = App()
    node_hook = NodeEnterHook()
    hooked_app.add_hook(node_hook)
    benchmark_app = App()
    benchmark_app.add_hook(NoOpHook())

    warmup = 10
    iterations = 1000
    results = {}
    for size in (3, 10, 30):
        graph = build_graph(size)

        updates = [update async for update in graph.astream({"steps": []}, stream_mode="updates")]

        assert len(updates) == size
        assert updates[-1] == {f"node_{size - 1}": {"steps": list(range(1, size + 1))}}

        print(f"{size} nodes -> {len(updates)} updates")

        adapter = LangGraphAdapter(graph, stream_mode="updates")

        ctx = AgentContext(
            run=RunContext(run_id=f"bench-{size}", endpoint="/graph"),
            app=app,
        )

        adapter_updates = []

        async for event in adapter.stream({"steps": []}, ctx):
            if event.type == StreamEventType.ERROR:
                raise RuntimeError(event.data["error"])

            if event.type == StreamEventType.TOKEN:
                adapter_updates.append({event.data["node"]: event.data["updates"]})

        assert adapter_updates == updates

        print(f"{size} nodes -> Adapter matches native")

        node_hook.nodes.clear()

        hook_ctx = AgentContext(
            run=RunContext(
                run_id=f"hook-check-{size}",
                endpoint="/graph",
            ),
            app=hooked_app,
        )
        async for event in adapter.stream({"steps": []}, hook_ctx):
            if event.type == StreamEventType.ERROR:
                raise RuntimeError(event.data["error"])

        assert node_hook.nodes == [f"node_{i}" for i in range(size)]

        print(f"{size} nodes -> Hook verified")

        timings: dict[str, list[float]] = {
            "Native": [],
            "Adapter": [],
            "Adapter + Hook": [],
        }

        for i in range(warmup + iterations):
            ctx = AgentContext(
                run=RunContext(
                    run_id=f"bench-{size}-{i}",
                    endpoint="/graph",
                ),
                app=app,
            )

            hook_ctx = AgentContext(
                run=RunContext(
                    run_id=f"hook-{size}-{i}",
                    endpoint="/graph",
                ),
                app=benchmark_app,
            )

            streams = [
                ("Native", graph.astream({"steps": []}, stream_mode="updates")),
                ("Adapter", adapter.stream({"steps": []}, ctx)),
                ("Adapter + Hook", adapter.stream({"steps": []}, hook_ctx)),
            ]

            offset = i % len(streams)
            streams = streams[offset:] + streams[:offset]

            for name, stream in streams:
                elapsed = await measure(stream)

                if i >= warmup:
                    timings[name].append(elapsed)

        results[size] = (adapter, timings)

    # The shim affects the whole process, so finish all unpatched runs first.
    if find_spec("fast_langgraph") is not None:
        from fast_langgraph.shim import patch_langgraph

        with redirect_stdout(None):
            patched = patch_langgraph(verbose=False)
        if not patched:
            raise RuntimeError("Could not apply the fast-langgraph shim")

        print(f"fast-langgraph {version('fast-langgraph')}")
        for size, (adapter, timings) in results.items():
            samples = []
            for i in range(warmup + iterations):
                ctx = AgentContext(
                    run=RunContext(run_id=f"shim-{size}-{i}", endpoint="/graph"),
                    app=app,
                )
                elapsed = await measure(adapter.stream({"steps": []}, ctx))
                if i >= warmup:
                    samples.append(elapsed)
            timings["Adapter + Shim"] = samples
    else:
        print("Skipped optional shim (fast-langgraph not installed).")

    print(
        f"\nPython {platform.python_version()}, LangGraph {version('langgraph')}, "
        f"{platform.platform()}, {platform.processor() or platform.machine()}\n"
    )
    print(
        "| Nodes | Mode | Median (ms) | p95 (ms) | Median/chunk (us) | "
        "p95/chunk (us) | Median overhead |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|")

    for size, (_, timings) in results.items():
        native_median = median(timings["Native"])
        for name, samples in timings.items():
            med = median(samples)
            p95 = quantiles(samples, n=100, method="inclusive")[94]
            overhead = (med - native_median) / native_median * 100
            print(
                f"| {size} | {name} | {med:.3f} | {p95:.3f} | "
                f"{med * 1000 / size:.2f} | {p95 * 1000 / size:.2f} | {overhead:.2f}% |"
            )


if __name__ == "__main__":
    asyncio.run(main())
