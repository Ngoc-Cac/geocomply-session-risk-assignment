import asyncio
import unittest

from hamcrest import assert_that, equal_to
from replayer.engine import replay_once


class FakeClock:
    def __init__(self, start: float = 0.0):
        self.time = start

    def now(self) -> float:
        return self.time

    async def wait_until(self, deadline: float) -> None:
        self.time = max(self.time, deadline)


class ReplayEngineTest(unittest.IsolatedAsyncioTestCase):
    async def test_scaled_schedule_keeps_missing_timestamps_in_place(self):
        rows = [
            {"session_id": "first", "event_ts": "2026-09-01T01:00:00Z"},
            {"session_id": "missing", "event_ts": ""},
            {"session_id": "next", "event_ts": "2026-09-01T02:00:00Z"},
            {"session_id": "last", "event_ts": "2026-09-01T02:30:00Z"},
        ]
        clock = FakeClock(start=10.0)
        sent = []

        async def send(batch):
            for event in batch:
                sent.append((event["session_id"], clock.now()))

        await replay_once(
            rows,
            send=send,
            speed=3600,
            workers=1,
            batch_event=False,
            clock=clock,
        )

        assert_that(
            sent,
            equal_to(
                [("first", 10.0), ("missing", 10.0), ("next", 11.0), ("last", 11.5)],
            ),
        )

    async def test_batch_event_groups_only_similar_timestamps(self):
        rows = [
            {"session_id": "a", "event_ts": "2026-09-01T01:00:00Z"},
            {"session_id": "b", "event_ts": "2026-09-01T01:00:30Z"},
            {"session_id": "c", "event_ts": "2026-09-01T01:01:15Z"},
            {"session_id": "missing", "event_ts": ""},
            {"session_id": "d", "event_ts": "2026-09-01T01:01:30Z"},
        ]
        batches = []

        async def send(batch):
            batches.append([event["session_id"] for event in batch])

        await replay_once(
            rows,
            send=send,
            speed=None,
            workers=1,
            batch_event=True,
            clock=FakeClock(),
        )

        assert_that(batches, equal_to([["a", "b"], ["c"], ["missing"], ["d"]]))

    async def test_replay_keeps_sending_while_a_slow_request_is_pending(self):
        slow_started = asyncio.Event()
        fast_finished = asyncio.Event()
        sent = []

        async def send(batch):
            session_id = batch[0]["session_id"]
            if session_id == "slow":
                slow_started.set()
                await fast_finished.wait()
            else:
                await slow_started.wait()
                fast_finished.set()
            sent.append(session_id)

        async with asyncio.timeout(2):
            await replay_once(
                [{"session_id": "slow"}, {"session_id": "fast"}],
                send=send,
                speed=None,
                workers=2,
                batch_event=False,
                clock=FakeClock(),
            )

        assert_that(sent, equal_to(["fast", "slow"]))
