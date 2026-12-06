import asyncio
import csv
import logging
from collections.abc import Iterable, Iterator
from contextlib import suppress
from itertools import count
from pathlib import Path
from uuid import uuid4

import httpx

from .clock import ReplayClock
from .engine import Event, post_batch, replay_once
from .options import ReplayControlOptions, ReplayStartOptions

logger = logging.getLogger(__name__)


def _with_replay_ids(rows: Iterable[Event], suffix: str) -> Iterator[Event]:
    for row in rows:
        if session_id := row.get("session_id"):
            row = {**row, "session_id": f"{session_id}{suffix}"}
        yield row


class ReplayService:
    def __init__(self, source: Path, api_url: str):
        self.source = source
        self.api_url = api_url
        self._state = "idle"
        self._loop = False
        self._run_id = 0
        self._counts = dict.fromkeys(("stored", "duplicates", "rejected"), 0)
        self._clock = ReplayClock()
        self._task: asyncio.Task[None] | None = None

    def status(self) -> dict:
        paused = self._state == "running" and self._clock.paused
        return {
            "state": "paused" if paused else self._state,
            "run_id": self._run_id,
            "loop": self._loop,
            "paused": paused,
            **self._counts,
        }

    def start(self, options: ReplayStartOptions) -> dict | None:
        if self._task is not None and not self._task.done():
            return None

        self._state = "running"
        self._loop = options.loop
        self._run_id += 1
        self._counts = dict.fromkeys(self._counts, 0)
        self._clock = ReplayClock()
        self._task = asyncio.create_task(self._run(options))
        return self.status()

    def control(self, options: ReplayControlOptions) -> dict | None:
        if self._task is None or self._task.done():
            return None

        if options.loop is not None:
            self._loop = options.loop
        if options.paused is not None:
            self._clock.set_paused(options.paused)
        return self.status()

    async def close(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def _run(self, options: ReplayStartOptions) -> None:
        state = "completed"
        try:
            await self._run_passes(options)
        except Exception:
            logger.exception("Replay failed")
            state = "failed"
        finally:
            self._state = state
            self._loop = False

    async def _run_passes(self, options: ReplayStartOptions) -> None:
        async with httpx.AsyncClient(base_url=self.api_url, timeout=30) as client:

            async def send(batch: list[Event]) -> None:
                counts = await post_batch(client, batch)
                for name, value in counts.items():
                    self._counts[name] += value

            run_token = uuid4().hex
            for pass_number in count(1):
                with self.source.open(encoding="utf-8", newline="") as source:
                    rows: Iterable[Event] = csv.DictReader(source)
                    if options.loop or pass_number > 1:
                        rows = _with_replay_ids(rows, f"~{run_token}~{pass_number}")
                    dispatched = await replay_once(
                        rows,
                        send=send,
                        speed=options.resolved_speed(),
                        workers=options.workers,
                        batch_event=options.batch_event,
                        clock=self._clock,
                    )
                if not dispatched or not self._loop:
                    return
