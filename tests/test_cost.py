"""Tests for FastAgentic cost tracking module."""

from datetime import datetime, timedelta

import pytest
from structlog.testing import capture_logs

from fastagentic.context import UsageInfo, UserInfo
from fastagentic.cost.hooks import CostTrackingHook
from fastagentic.cost.tracker import (
    DEFAULT_PRICING,
    AggregationPeriod,
    CostAggregation,
    CostRecord,
    CostTracker,
    InMemoryCostStore,
    ModelPricing,
)
from fastagentic.hooks.base import HookContext, HookResultAction


class TestModelPricing:
    """Tests for ModelPricing class."""

    def test_basic_pricing(self):
        pricing = ModelPricing(
            model="test-model",
            input_cost_per_1k=0.001,
            output_cost_per_1k=0.002,
        )
        assert pricing.model == "test-model"
        assert pricing.input_cost_per_1k == 0.001
        assert pricing.output_cost_per_1k == 0.002

    def test_calculate_cost(self):
        pricing = ModelPricing(
            model="test-model",
            input_cost_per_1k=0.001,
            output_cost_per_1k=0.002,
        )
        cost = pricing.calculate_cost(input_tokens=1000, output_tokens=500)
        # (1000/1000 * 0.001) + (500/1000 * 0.002) = 0.001 + 0.001 = 0.002
        assert cost == pytest.approx(0.002)

    def test_calculate_cost_with_cache(self):
        pricing = ModelPricing(
            model="test-model",
            input_cost_per_1k=0.001,
            output_cost_per_1k=0.002,
            cached_input_cost_per_1k=0.0001,
        )
        cost = pricing.calculate_cost(
            input_tokens=1000,
            output_tokens=500,
            cached_tokens=500,
        )
        # (1000/1000 * 0.001) + (500/1000 * 0.002) + (500/1000 * 0.0001)
        # = 0.001 + 0.001 + 0.00005 = 0.00205
        assert cost == pytest.approx(0.00205)


class TestDefaultPricing:
    """Tests for default model pricing."""

    def test_gpt4o_pricing_exists(self):
        assert "gpt-4o" in DEFAULT_PRICING
        pricing = DEFAULT_PRICING["gpt-4o"]
        assert pricing.input_cost_per_1k > 0
        assert pricing.output_cost_per_1k > 0

    def test_claude_pricing_exists(self):
        assert "claude-3-5-sonnet-20241022" in DEFAULT_PRICING
        pricing = DEFAULT_PRICING["claude-3-5-sonnet-20241022"]
        assert pricing.cached_input_cost_per_1k is not None

    def test_gemini_pricing_exists(self):
        assert "gemini-1.5-pro" in DEFAULT_PRICING


class TestCostRecord:
    """Tests for CostRecord class."""

    def test_basic_record(self):
        record = CostRecord(
            run_id="run-123",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
            cost=0.01,
        )
        assert record.run_id == "run-123"
        assert record.total_tokens == 1500
        assert isinstance(record.datetime, datetime)

    def test_record_with_metadata(self):
        record = CostRecord(
            run_id="run-123",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
            cost=0.01,
            user_id="user-456",
            tenant_id="tenant-789",
            endpoint="/triage",
            metadata={"request_id": "req-abc"},
        )
        assert record.user_id == "user-456"
        assert record.metadata["request_id"] == "req-abc"


class TestInMemoryCostStore:
    """Tests for InMemoryCostStore class."""

    @pytest.mark.asyncio
    async def test_record_and_get(self):
        store = InMemoryCostStore()
        record = CostRecord(
            run_id="run-123",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
            cost=0.01,
        )

        await store.record(record)
        records = await store.get_records()

        assert len(records) == 1
        assert records[0].run_id == "run-123"

    @pytest.mark.asyncio
    async def test_filter_by_user(self):
        store = InMemoryCostStore()
        await store.record(
            CostRecord(
                run_id="run-1",
                model="gpt-4o",
                input_tokens=100,
                output_tokens=50,
                cost=0.01,
                user_id="user-A",
            )
        )
        await store.record(
            CostRecord(
                run_id="run-2",
                model="gpt-4o",
                input_tokens=100,
                output_tokens=50,
                cost=0.01,
                user_id="user-B",
            )
        )

        records = await store.get_records(user_id="user-A")
        assert len(records) == 1
        assert records[0].user_id == "user-A"

    @pytest.mark.asyncio
    async def test_max_records_trimmed(self):
        store = InMemoryCostStore(max_records=5)

        for i in range(10):
            await store.record(
                CostRecord(
                    run_id=f"run-{i}",
                    model="gpt-4o",
                    input_tokens=100,
                    output_tokens=50,
                    cost=0.01,
                )
            )

        records = await store.get_records(limit=100)
        assert len(records) == 5


class TestCostTracker:
    """Tests for CostTracker class."""

    @pytest.mark.asyncio
    async def test_record_cost(self):
        tracker = CostTracker()

        record = await tracker.record(
            run_id="run-123",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
            user_id="user-456",
        )

        assert record.run_id == "run-123"
        assert record.cost > 0

    @pytest.mark.asyncio
    async def test_calculate_cost(self):
        tracker = CostTracker()

        cost = tracker.calculate_cost(
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
        )

        assert cost > 0

    @pytest.mark.asyncio
    async def test_unknown_model_returns_zero(self):
        tracker = CostTracker()

        cost = tracker.calculate_cost(
            model="unknown-model",
            input_tokens=1000,
            output_tokens=500,
        )

        assert cost == 0.0

    @pytest.mark.asyncio
    async def test_custom_pricing(self):
        custom_pricing = ModelPricing(
            model="custom-model",
            input_cost_per_1k=0.01,
            output_cost_per_1k=0.02,
        )
        tracker = CostTracker()
        tracker.add_pricing(custom_pricing)

        cost = tracker.calculate_cost(
            model="custom-model",
            input_tokens=1000,
            output_tokens=500,
        )

        # (1000/1000 * 0.01) + (500/1000 * 0.02) = 0.01 + 0.01 = 0.02
        assert cost == pytest.approx(0.02)

    @pytest.mark.asyncio
    async def test_get_records(self):
        tracker = CostTracker()

        await tracker.record(
            run_id="run-1",
            model="gpt-4o",
            input_tokens=100,
            output_tokens=50,
            user_id="user-123",
        )
        await tracker.record(
            run_id="run-2",
            model="gpt-4o",
            input_tokens=200,
            output_tokens=100,
            user_id="user-456",
        )

        records = await tracker.get_records()
        assert len(records) == 2

        user_records = await tracker.get_records(user_id="user-123")
        assert len(user_records) == 1

    @pytest.mark.asyncio
    async def test_get_total_cost(self):
        tracker = CostTracker()

        await tracker.record(
            run_id="run-1",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
        )
        await tracker.record(
            run_id="run-2",
            model="gpt-4o",
            input_tokens=2000,
            output_tokens=1000,
        )

        total = await tracker.get_total_cost()
        assert total > 0

    @pytest.mark.asyncio
    async def test_aggregate_by_day(self):
        tracker = CostTracker()

        await tracker.record(
            run_id="run-1",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=500,
            user_id="user-123",
            endpoint="/triage",
        )
        await tracker.record(
            run_id="run-2",
            model="claude-3-5-sonnet-20241022",
            input_tokens=2000,
            output_tokens=1000,
            user_id="user-456",
            endpoint="/chat",
        )

        aggregation = await tracker.aggregate(AggregationPeriod.DAY)

        assert aggregation.total_requests == 2
        assert aggregation.total_cost > 0
        assert len(aggregation.by_model) == 2
        assert len(aggregation.by_user) == 2
        assert len(aggregation.by_endpoint) == 2


class TestGetPricing:
    """get_pricing picks the most specific known model for versioned ids (#55)."""

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
            ("gpt-4o-2024-08-06", "gpt-4o"),
            ("gpt-4-0613", "gpt-4"),
        ],
    )
    def test_versioned_id_uses_longest_matching_name(self, model, expected):
        assert CostTracker().get_pricing(model) == DEFAULT_PRICING[expected]

    @pytest.mark.parametrize("model", ["gpt", "claude-3", "unknown-model"])
    def test_partial_or_unknown_name_has_no_pricing(self, model):
        assert CostTracker().get_pricing(model) is None

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("openai/gpt-4o", "gpt-4o"),
            ("openai:gpt-4o", "gpt-4o"),
            ("anthropic/claude-3-5-haiku-20241022", "claude-3-5-haiku-20241022"),
            ("anthropic/claude-3-5-sonnet-20241022", "claude-3-5-sonnet-20241022"),
            ("openai/gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
            ("openai:gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
        ],
    )
    def test_provider_prefixed_model_resolves_to_bare_pricing(self, model, expected):
        assert CostTracker().get_pricing(model) == DEFAULT_PRICING[expected]

    def test_exact_prefixed_pricing_wins_over_stripped_fallback(self):
        custom = ModelPricing("openai/gpt-4o", 0.5, 1.0)
        tracker = CostTracker(pricing={"openai/gpt-4o": custom})
        assert tracker.get_pricing("openai/gpt-4o") == custom

    @pytest.mark.parametrize(
        "model",
        ["", "openai/", ":gpt-4o", "openai/unknown-model", "bedrock/unknown:0"],
    )
    def test_empty_or_prefixed_unknown_model_has_no_pricing(self, model):
        assert CostTracker().get_pricing(model) is None

    def test_calculate_cost_prices_provider_prefixed_models(self):
        tracker = CostTracker()
        bare_gpt = tracker.calculate_cost("gpt-4o", 1000, 500)
        assert tracker.calculate_cost("openai/gpt-4o", 1000, 500) == pytest.approx(bare_gpt)
        assert tracker.calculate_cost("openai:gpt-4o", 1000, 500) == pytest.approx(bare_gpt)

        bare_haiku = tracker.calculate_cost("claude-3-5-haiku-20241022", 1000, 500)
        assert tracker.calculate_cost(
            "anthropic/claude-3-5-haiku-20241022", 1000, 500
        ) == pytest.approx(bare_haiku)
        assert bare_haiku > 0

    def test_unknown_model_logs_warning_once(self):
        tracker = CostTracker()
        with capture_logs() as logs:
            assert tracker.calculate_cost("unknown-model", 1000, 500) == 0.0
            assert tracker.calculate_cost("unknown-model", 2000, 1000) == 0.0
            assert tracker.calculate_cost("openai/unknown-model", 500, 250) == 0.0
            assert tracker.calculate_cost("openai/unknown-model", 500, 250) == 0.0

        assert logs == [
            {
                "event": "No pricing found for model; returning 0.0",
                "log_level": "warning",
                "model": "unknown-model",
            },
            {
                "event": "No pricing found for model; returning 0.0",
                "log_level": "warning",
                "model": "openai/unknown-model",
            },
        ]

    def test_adding_pricing_clears_warned_state(self):
        tracker = CostTracker()
        with capture_logs() as logs:
            assert tracker.calculate_cost("custom-later", 1000, 0) == 0.0
        assert len(logs) == 1

        tracker.add_pricing(ModelPricing("custom-later", 0.01, 0.02))
        with capture_logs() as logs:
            assert tracker.calculate_cost("custom-later", 1000, 0) == pytest.approx(0.01)
        assert logs == []


class TestCostAggregation:
    """Tests for CostAggregation class."""

    def test_aggregation_fields(self):
        now = datetime.now()
        agg = CostAggregation(
            period=AggregationPeriod.DAY,
            start_time=now,
            end_time=now + timedelta(days=1),
            total_cost=10.5,
            total_input_tokens=10000,
            total_output_tokens=5000,
            total_requests=100,
        )

        assert agg.period == AggregationPeriod.DAY
        assert agg.total_cost == 10.5
        assert agg.total_requests == 100


class TestAggregationPeriod:
    """Tests for AggregationPeriod enum."""

    def test_period_values(self):
        assert AggregationPeriod.HOUR.value == "hour"
        assert AggregationPeriod.DAY.value == "day"
        assert AggregationPeriod.WEEK.value == "week"
        assert AggregationPeriod.MONTH.value == "month"


class TestCostTrackingHook:
    """Tests for CostTrackingHook class."""

    @pytest.mark.asyncio
    async def test_on_llm_end_records_cost(self):
        tracker = CostTracker()
        hook = CostTrackingHook(tracker)

        ctx = HookContext(
            run_id="run-123",
            endpoint="/triage",
            user=UserInfo(id="user-456"),
            usage=UsageInfo(input_tokens=1000, output_tokens=500),
            metadata={"model": "gpt-4o"},
        )

        result = await hook.on_llm_end(ctx)

        assert result.action == HookResultAction.PROCEED

        records = await tracker.get_records()
        assert len(records) == 1
        assert records[0].model == "gpt-4o"
        assert records[0].input_tokens == 1000

    @pytest.mark.asyncio
    async def test_on_llm_end_no_usage(self):
        tracker = CostTracker()
        hook = CostTrackingHook(tracker)

        ctx = HookContext(
            run_id="run-123",
            endpoint="/triage",
        )

        result = await hook.on_llm_end(ctx)

        assert result.action == HookResultAction.PROCEED

        records = await tracker.get_records()
        assert len(records) == 0

    @pytest.mark.asyncio
    async def test_on_response_adds_cost_metadata(self):
        tracker = CostTracker()
        hook = CostTrackingHook(tracker)

        ctx = HookContext(
            run_id="run-123",
            endpoint="/triage",
            usage=UsageInfo(input_tokens=1000, output_tokens=500),
            metadata={"model": "gpt-4o"},
        )

        result = await hook.on_response(ctx)

        assert result.action == HookResultAction.PROCEED
        assert "total_cost" in ctx.metadata
        assert ctx.metadata["total_cost"] > 0


class TestPricingFromLitellm:
    """Price from LiteLLM's table instead of the built-in one."""

    def test_issue_example_models_are_priced(self):
        litellm = pytest.importorskip("litellm")
        tracker = CostTracker.from_litellm()

        # The issue names "anthropic/claude-3-5-haiku-20241022"; the installed table
        # currently spells that family with a provider suffix instead of a prefix, so
        # use whichever keys this table actually has rather than pinning a spelling.
        model = "gpt-4o-mini"
        haiku = next(k for k in litellm.model_cost if "claude-3-5-haiku-20241022" in k)
        for model in (model, haiku):
            pricing = tracker.get_pricing(model)
            assert pricing is not None, model
            entry = litellm.model_cost[model]
            assert pricing.input_cost_per_1k == pytest.approx(entry["input_cost_per_token"] * 1000)
            assert pricing.output_cost_per_1k == pytest.approx(
                entry["output_cost_per_token"] * 1000
            )

    def test_cached_read_price_is_carried_when_the_table_has_one(self):
        litellm = pytest.importorskip("litellm")
        tracker = CostTracker.from_litellm()

        priced = [
            m
            for m in litellm.model_cost
            if isinstance(litellm.model_cost[m], dict)
            and litellm.model_cost[m].get("cache_read_input_token_cost") is not None
        ]
        assert priced, "the installed table has no cached-input price to check"
        model = priced[0]
        assert tracker.get_pricing(model).cached_input_cost_per_1k == pytest.approx(
            litellm.model_cost[model]["cache_read_input_token_cost"] * 1000
        )

    def test_custom_pricing_wins_over_the_table(self):
        pytest.importorskip("litellm")
        tracker = CostTracker.from_litellm(
            pricing={"gpt-4o-mini": ModelPricing("gpt-4o-mini", 1.0, 2.0)}
        )
        assert tracker.get_pricing("gpt-4o-mini").input_cost_per_1k == 1.0

    def test_entries_without_any_price_are_skipped(self):
        pytest.importorskip("litellm")
        from fastagentic.cost.tracker import _pricing_from_litellm

        pricing = _pricing_from_litellm(
            {
                "priced": {"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002},
                "embedding-only": {"input_cost_per_token": 0.0000001},
                "unpriced": {"max_tokens": 100},
                "not-a-dict": 3,
            }
        )
        assert set(pricing) == {"priced", "embedding-only"}
        assert pricing["embedding-only"].output_cost_per_1k == 0.0
        assert pricing["priced"].cached_input_cost_per_1k is None

    def test_missing_litellm_raises_an_import_error_naming_the_extra(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def no_litellm(name, *args, **kwargs):
            if name == "litellm":
                raise ImportError("no litellm")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_litellm)
        with pytest.raises(ImportError, match=r"fastagentic\[litellm\]"):
            CostTracker.from_litellm()
