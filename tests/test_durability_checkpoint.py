"""Tests for durable checkpoint timestamp compatibility."""

from datetime import datetime, timezone

from fastagentic.durability.checkpoint import Checkpoint


def test_from_dict_makes_legacy_naive_timestamp_utc_aware():
    checkpoint = Checkpoint.from_dict(
        {
            "checkpoint_id": "checkpoint-1",
            "run_id": "run-1",
            "created_at": "2026-01-02T03:04:05",
        }
    )

    assert checkpoint.created_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert checkpoint.created_at.utcoffset().total_seconds() == 0


def test_from_dict_preserves_explicit_timezone_offset():
    checkpoint = Checkpoint.from_dict(
        {
            "checkpoint_id": "checkpoint-2",
            "run_id": "run-2",
            "created_at": "2026-01-02T03:04:05+05:30",
        }
    )

    assert checkpoint.created_at.isoformat() == "2026-01-02T03:04:05+05:30"
