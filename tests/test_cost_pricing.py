"""Pricing lookups for provider-prefixed model names."""

import logging

from fastagentic.cost.tracker import CostTracker


def test_provider_prefixed_models_resolve_to_bare_pricing():
    tracker = CostTracker()
    for name in ("openai/gpt-4o", "openai:gpt-4o", "gpt-4o"):
        assert tracker.get_pricing(name) is tracker.get_pricing("gpt-4o")

    assert tracker.get_pricing("anthropic/claude-3-5-haiku-20241022") is not None
    assert tracker.get_pricing("unknown/model") is None


def test_unknown_model_warns_once(caplog):
    tracker = CostTracker()
    with caplog.at_level(logging.WARNING, logger="fastagentic.cost.tracker"):
        tracker.calculate_cost("unknown/model", 10, 10)
        tracker.calculate_cost("unknown/model", 10, 10)
    warnings = [r for r in caplog.records if "unknown/model" in r.getMessage()]
    assert len(warnings) == 1
