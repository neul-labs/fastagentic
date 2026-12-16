"""Keep rendered Kubernetes probes aligned with the runtime's registered routes."""

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML is required for chart validation")

ROOT = Path(__file__).resolve().parents[1]
HELM = shutil.which("helm")


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        [
            "--set",
            "ingress.enabled=false,autoscaling.enabled=false,podDisruptionBudget.enabled=false",
        ],
    ],
)
@pytest.mark.skipif(HELM is None, reason="Helm is required to render the runtime chart")
def test_default_probe_paths_are_registered_health_routes(overrides):
    rendered = subprocess.run(
        [HELM, "template", "probe-test", str(ROOT / "charts/runtime"), *overrides],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    deployment = next(
        doc for doc in yaml.safe_load_all(rendered) if doc and doc["kind"] == "Deployment"
    )
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    module = ast.parse((ROOT / "src/fastagentic/app.py").read_text())
    health_routes = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "_register_health_routes"
    )
    routes = {
        decorator.args[0].value
        for node in ast.walk(health_routes)
        if isinstance(node, ast.AsyncFunctionDef)
        for decorator in node.decorator_list
        if isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "get"
        and decorator.args
        and isinstance(decorator.args[0], ast.Constant)
    }
    expected = {"livenessProbe": "/health", "readinessProbe": "/ready", "startupProbe": "/ready"}
    for probe, path in expected.items():
        assert container[probe]["httpGet"]["path"] == path
        assert path in routes
        assert container[probe]["httpGet"]["port"] == container["ports"][0]["containerPort"]
