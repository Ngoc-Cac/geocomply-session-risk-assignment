import json
import os
import unittest
from urllib.request import Request, urlopen
from uuid import uuid4

from hamcrest import assert_that, equal_to, instance_of


class ReceiptTest(unittest.TestCase):
    def test_posted_session_is_visible_and_replay_is_idempotent(self):
        # Given a session that is not already in the demo.
        url = os.environ["API_URL"]
        session = {
            "session_id": f"test-{uuid4()}-O'Brien",
            "account_id": "O'Brien",
            "sensor_payload": "{",
            "event_ts": "",
        }
        request = Request(
            f"{url}/sessions",
            data=json.dumps(session).encode(),
            headers={"Content-Type": "application/json"},
        )

        # When the same event is posted twice and the watcher reads its receipt.
        with urlopen(request, timeout=5) as response:
            created_status = response.status
            receipt = json.load(response)
        with urlopen(request, timeout=5) as response:
            replay_status = response.status
            replay = json.load(response)
        with urlopen(
            f"{url}/sessions?after={receipt['id'] - 1}", timeout=5
        ) as response:
            observed = json.load(response)

        # Then there is exactly one receipt for the event.
        assert_that(created_status, equal_to(201))
        assert_that(replay_status, equal_to(200))
        assert_that(replay, equal_to(receipt))
        assert_that(observed, equal_to([receipt]))
        assert_that(receipt["session_id"], equal_to(session["session_id"]))
        assert_that(receipt["account_id"], equal_to(session["account_id"]))
        assert_that(receipt["received_at"], instance_of(str))
