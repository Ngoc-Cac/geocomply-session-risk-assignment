import json
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from datetime import datetime
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

type Event = dict[str, str]


def event_time(event: Event) -> datetime | None:
    try:
        timestamp = datetime.fromisoformat(event.get("event_ts") or "")
    except ValueError:
        return None
    return timestamp if timestamp.tzinfo is not None else None


def _chunks(rows: Iterable[Event], size: int) -> Iterable[list[Event]]:
    batch: list[Event] = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def replay(
    rows: Iterable[Event],
    send: Callable[[list[Event]], dict[str, int]],
    report: Callable[[str], None],
    *,
    speed: float | None,
    workers: int,
    batch_size: int = 100,
    clock: Callable[[], float] = monotonic,
    pause: Callable[[float], None] = sleep,
) -> None:
    def send_and_report(batch: list[Event]) -> None:
        counts = send(batch)
        for outcome, count in counts.items():
            for _ in range(count):
                report(outcome)

    first_event = None
    started = 0.0
    pending = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in _chunks(rows, batch_size):
            if len(pending) == workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()

            if speed is not None:
                # pace by the first event timestamp seen in this batch
                timestamp = next(
                    (event_time(row) for row in batch if event_time(row) is not None),
                    None,
                )
                if timestamp is not None:
                    if first_event is None:
                        first_event, started = timestamp, clock()
                    deadline = (
                        started + (timestamp - first_event).total_seconds() / speed
                    )
                    if (delay := deadline - clock()) > 0:
                        pause(delay)

            pending.add(pool.submit(send_and_report, batch))

        for future in as_completed(pending):
            future.result()


def post_batch(api_url: str, events: list[Event]) -> dict[str, int]:
    request = Request(
        f"{api_url}/sessions",
        data=json.dumps(events).encode(),
        headers={"Content-Type": "application/json"},
    )
    delays = iter((0.5, 1.0))
    while True:
        try:
            with urlopen(request, timeout=30) as response:
                body = json.load(response)
                if isinstance(body, list):
                    # legacy/unexpected
                    return {"stored": len(body), "duplicates": 0, "rejected": 0}
                if "results" in body:
                    return {
                        "stored": body.get("stored", 0),
                        "duplicates": body.get("duplicates", 0),
                        "rejected": body.get("unscored", 0),
                    }
                # single-record response
                outcome = "duplicates" if response.status == 200 else "stored"
                rejected = 1 if body.get("error") else 0
                return {
                    "stored": 0 if outcome == "duplicates" else 1,
                    "duplicates": 1 if outcome == "duplicates" else 0,
                    "rejected": rejected,
                }
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError):
                error.close()
                if error.code == 422:
                    print(f"Rejected batch of {len(events)}: HTTP 422")
                    return {"stored": 0, "duplicates": 0, "rejected": len(events)}
                if error.code < 500 and error.code != 429:
                    raise
            delay = next(delays, None)
            if delay is None:
                raise
            sleep(delay)
