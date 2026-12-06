import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable, Iterator
from datetime import datetime, timedelta

import httpx

from .clock import Clock

logger = logging.getLogger(__name__)

type Event = dict[str, str]
_BATCH_WINDOW = timedelta(seconds=30)
_MAX_BATCH_SIZE = 100


def event_time(event: Event) -> datetime | None:
    try:
        timestamp = datetime.fromisoformat(event.get("event_ts") or "")
    except ValueError:
        return None
    return timestamp if timestamp.tzinfo is not None else None


def _batches(
    rows: Iterable[Event], batch_event: bool
) -> Iterator[tuple[datetime | None, list[Event]]]:
    if not batch_event:
        for row in rows:
            yield event_time(row), [row]
        return

    batch: list[Event] = []
    first = earliest = latest = None
    for row in rows:
        timestamp = event_time(row)
        if timestamp is not None and earliest is not None and latest is not None:
            start = min(earliest, timestamp)
            end = max(latest, timestamp)
            if end - start <= _BATCH_WINDOW and len(batch) < _MAX_BATCH_SIZE:
                batch.append(row)
                earliest, latest = start, end
                continue

        if batch:
            yield first, batch
        first = earliest = latest = timestamp
        batch = [row]
    if batch:
        yield first, batch


async def post_batch(client: httpx.AsyncClient, events: list[Event]) -> dict[str, int]:
    delays = iter((0.5, 1.0))
    while True:
        try:
            response = await client.post("/sessions", json=events)
            if response.status_code == 422:
                logger.warning("Rejected batch of %d sessions: HTTP 422", len(events))
                return {"stored": 0, "duplicates": 0, "rejected": len(events)}
            response.raise_for_status()
        except httpx.HTTPError as error:
            if isinstance(error, httpx.HTTPStatusError):
                status = error.response.status_code
                if status != 429 and not 500 <= status < 600:
                    raise
            delay = next(delays, None)
            if delay is None:
                raise
            await asyncio.sleep(delay)
        else:
            break

    body = response.json()
    return {
        "stored": body["stored"],
        "duplicates": body["duplicates"],
        "rejected": body["unscored"],
    }


async def replay_once(
    rows: Iterable[Event],
    *,
    send: Callable[[list[Event]], Awaitable[None]],
    speed: float | None,
    workers: int,
    batch_event: bool,
    clock: Clock,
) -> bool:
    """Dispatch one CSV pass and return whether it contained any events."""
    slots = asyncio.Semaphore(workers)
    anchor_event: datetime | None = None
    anchor_at = 0.0
    dispatched = False

    async def send_with_slot(batch: list[Event]) -> None:
        try:
            await send(batch)
        finally:
            slots.release()

    async with asyncio.TaskGroup() as requests:
        for timestamp, batch in _batches(rows, batch_event):
            await slots.acquire()
            due = clock.now()
            if speed is not None and timestamp is not None:
                if anchor_event is None:
                    anchor_event, anchor_at = timestamp, due
                due = anchor_at + (timestamp - anchor_event).total_seconds() / speed
            await clock.wait_until(due)
            requests.create_task(send_with_slot(batch))
            dispatched = True

    return dispatched
