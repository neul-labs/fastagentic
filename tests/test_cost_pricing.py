"""CostTracker pricing from LiteLLM."""

from fastagentic.cost.tracker import CostTracker


def test_from_litellm_seeds_prices():
    pytest = __import__("pytest")
    pytest.importorskip("litellm")
    import litellm

    tracker = CostTracker.from_litellm()
    for name in ("gpt-4o-mini", "anthropic/claude-3-5-haiku-20241022"):
        info = litellm.model_cost[name]
        pricing = tracker.get_pricing(name)
        assert pricing is not None
        assert pricing.input_cost_per_1k == pytest.approx(info["input_cost_per_token"] * 1000)
        assert pricing.output_cost_per_1k == pytest.approx(info["output_cost_per_token"] * 1000)
