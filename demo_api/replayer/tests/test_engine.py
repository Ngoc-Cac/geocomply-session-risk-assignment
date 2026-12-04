import unittest
from threading import Barrier

from hamcrest import assert_that, equal_to
from replayer.engine import replay


class ReplayTest(unittest.TestCase):
    def test_scaled_schedule_keeps_missing_timestamps_in_place(self):
        rows = [
            {"session_id": "first", "event_ts": "2026-09-01T01:00:00Z"},
            {"session_id": "missing", "event_ts": ""},
            {"session_id": "next", "event_ts": "2026-09-01T02:00:00Z"},
            {"session_id": "last", "event_ts": "2026-09-01T02:30:00Z"},
        ]
        now = 10.0
        sent = []

        def pause(seconds):
            nonlocal now
            now += seconds

        def send(batch):
            for event in batch:
                sent.append((event["session_id"], now))
            return {"stored": len(batch), "duplicates": 0, "rejected": 0}

        outcomes = []
        replay(
            rows,
            send,
            outcomes.append,
            speed=3600,
            workers=1,
            batch_size=1,
            clock=lambda: now,
            pause=pause,
        )

        assert_that(
            sent,
            equal_to(
                [("first", 10.0), ("missing", 10.0), ("next", 11.0), ("last", 11.5)],
            ),
        )
        assert_that(outcomes, equal_to(["stored"] * 4))

    def test_replay_keeps_sending_while_a_slow_request_is_pending(self):
        started = Barrier(2, timeout=1)
        release = Barrier(2, timeout=1)
        outcomes = []

        def send(batch):
            if batch[0]["session_id"] == "slow":
                started.wait()
                release.wait()
            return {"stored": 1, "duplicates": 0, "rejected": 0}

        def report(outcome):
            outcomes.append(outcome)
            if outcome == "stored" and len(outcomes) == 1:
                started.wait()
                release.wait()

        replay(
            [{"session_id": "slow"}, {"session_id": "fast"}],
            send,
            report,
            speed=None,
            workers=2,
            batch_size=1,
        )

        assert_that(outcomes, equal_to(["stored", "stored"]))
