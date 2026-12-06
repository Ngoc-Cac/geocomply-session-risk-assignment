import json
import os
import unittest
from urllib.request import Request, urlopen
from uuid import uuid4

import psycopg
from hamcrest import assert_that, equal_to, has_entries, has_length, is_


class IngestApiTest(unittest.TestCase):
    def test_batch_is_scored_stored_and_idempotent(self):
        # Given one scorable row and one row the model cannot score.
        url = os.environ["API_URL"]
        token = uuid4().hex[:8]
        good = {
            "session_id": f"good-{token}",
            "account_id": f"acct-{token}",
            "event_ts": "2026-09-01T01:00:00Z",
            "handshake_ms": "24",
            "step_ratio": "0.21",
            "sensor_consistency": "",
            "retry_count": "0",
            "granted_permissions": "camera;location",
            "sensor_payload": json.dumps({"accel": {"var": 0.1, "n": 10}}),
        }
        bad = dict(good)
        bad["session_id"] = f"bad-{token}"
        bad["sensor_payload"] = "{"

        request = Request(
            f"{url}/sessions",
            data=json.dumps([good, bad]).encode(),
            headers={"Content-Type": "application/json"},
        )

        # When the same batch is posted twice.
        with urlopen(request, timeout=10) as response:
            created_status = response.status
            created = json.load(response)
        with urlopen(request, timeout=10) as response:
            replay_status = response.status
            replayed = json.load(response)

        # Then the API acknowledges ingest without returning per-row scoring results.
        assert_that(created_status, equal_to(201))
        assert_that(replay_status, equal_to(200))
        assert_that(
            created,
            has_entries(
                message="Received successfully",
                received=2,
                stored=2,
                duplicates=0,
                unscored=1,
            ),
        )
        assert_that(
            replayed,
            has_entries(
                message="Received successfully",
                received=2,
                stored=0,
                duplicates=2,
                unscored=1,
            ),
        )
        assert_that("results" in created, is_(False))

        dsn = os.environ["DATABASE_URL"]
        with psycopg.connect(dsn, connect_timeout=5) as connection:
            scored = connection.execute(
                "SELECT session_id, payload->>'session_id' AS payload_id, verdict, model_version, risk_probability "
                "FROM session_events WHERE session_id = %s",
                (good["session_id"],),
            ).fetchall()
            unscored = connection.execute(
                "SELECT session_id, payload->>'session_id' AS payload_id, error FROM session_events_unscored WHERE session_id = %s",
                (bad["session_id"],),
            ).fetchall()

        assert_that(scored, has_length(1))
        assert_that(scored[0][0], equal_to(scored[0][1]))
        assert_that(scored[0][2], equal_to("clear"))
        assert_that(scored[0][3], equal_to("baseline-v0.1.1"))
        assert_that(scored[0][4] is not None, is_(True))
        assert_that(unscored, has_length(1))
        assert_that(unscored[0][0], equal_to(unscored[0][1]))
        assert_that(unscored[0][2] is not None, is_(True))
