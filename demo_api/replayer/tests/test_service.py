import asyncio
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from hamcrest import assert_that, equal_to, has_entries
from replayer.clock import ReplayClock
from replayer.server import create_app


class ReplayServiceTest(unittest.IsolatedAsyncioTestCase):
    def test_pause_freezes_the_replay_clock(self):
        now = 10.0
        with patch("replayer.clock.monotonic", new=lambda: now):
            clock = ReplayClock()
            clock.set_paused(True)
            now = 15.0
            assert_that(clock.now(), equal_to(10.0))

            clock.set_paused(False)
            now = 16.0
            assert_that(clock.now(), equal_to(11.0))

    async def test_pause_and_unloop_control_the_same_active_run(self):
        deliveries = asyncio.Queue()
        release_request = asyncio.Semaphore(0)
        stored_ids = {"first", "second"}

        async def send(_client, batch):
            session_id = batch[0]["session_id"]
            deliveries.put_nowait(session_id.split("~", 1)[0])
            await release_request.acquire()
            created = session_id not in stored_ids
            stored_ids.add(session_id)
            return {
                "stored": int(created),
                "duplicates": int(not created),
                "rejected": 0,
            }

        with TemporaryDirectory() as directory:
            source = Path(directory) / "sessions.csv"
            source.write_text("session_id\nfirst\nsecond\n", encoding="utf-8")
            with patch.dict(
                os.environ, REPLAY_CSV=str(source), API_URL="http://ingest"
            ):
                app = create_app()

            transport = httpx.ASGITransport(app=app)
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=transport, base_url="http://replay"
                ) as client,
                asyncio.timeout(3),
            ):
                with patch("replayer.service.post_batch", new=send):
                    started = await client.post(
                        "/replay", json={"loop": True, "no_wait": True, "workers": 1}
                    )
                    assert_that(started.status_code, equal_to(202))

                    for session_id in ("first", "second"):
                        assert_that(await deliveries.get(), equal_to(session_id))
                        release_request.release()
                    assert_that(await deliveries.get(), equal_to("first"))

                    paused = await client.patch("/replay", json={"paused": True})
                    assert_that(paused.status_code, equal_to(200))
                    assert_that(
                        paused.json(), has_entries(state="paused", loop=True, run_id=1)
                    )
                    duplicate_start = await client.post("/replay")
                    assert_that(duplicate_start.status_code, equal_to(409))

                    release_request.release()
                    with self.assertRaises(TimeoutError):
                        await asyncio.wait_for(deliveries.get(), timeout=0.05)

                    resumed = await client.patch(
                        "/replay", json={"paused": False, "loop": False}
                    )
                    assert_that(resumed.status_code, equal_to(200))
                    assert_that(await deliveries.get(), equal_to("second"))
                    release_request.release()

                    status = (await client.get("/replay")).json()
                    while status["state"] == "running":
                        await asyncio.sleep(0)
                        status = (await client.get("/replay")).json()
                    assert_that(
                        status,
                        has_entries(
                            state="completed", run_id=1, stored=4, duplicates=0
                        ),
                    )
