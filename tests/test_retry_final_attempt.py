from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from fastagentic.reliability.retry import RetryExhausted, RetryPolicy, with_retry


class TestRetryFinalAttempt(IsolatedAsyncioTestCase):
    async def test_single_attempt_propagates_original_error(self):
        error = ValueError("invalid input")
        with self.assertRaises(ValueError) as caught:
            await RetryPolicy(max_attempts=1).execute(AsyncMock(side_effect=error))
        self.assertIs(caught.exception, error)

    async def test_permanent_error_after_timeout(self):
        call = AsyncMock(side_effect=[TimeoutError(), ValueError("invalid input")])
        with self.assertRaises(ValueError):
            await RetryPolicy(max_attempts=2, initial_delay_ms=0).execute(call)
        self.assertEqual(call.await_count, 2)

    async def test_exhausted_timeouts_keep_cause(self):
        error = TimeoutError()
        call = AsyncMock(side_effect=error)
        with self.assertRaises(RetryExhausted) as caught:
            await RetryPolicy(max_attempts=3, initial_delay_ms=0).execute(call)
        self.assertEqual(call.await_count, 3)
        self.assertIs(caught.exception.__cause__, error)

    async def test_wrapper_preserves_metadata(self):
        @with_retry()
        async def example():
            """Example operation."""
            return 42

        self.assertEqual(example.__name__, "example")
        self.assertEqual(example.__doc__, "Example operation.")
        self.assertEqual(await example(), 42)
