import csv
import json
import logging
import math
import os
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

from .engine import post_batch, replay

logger = logging.getLogger(__name__)


class ReplayService:
    def __init__(self, source: Path, api_url: str):
        self.source = source
        self.api_url = api_url
        self._lock = Lock()
        self._state = "idle"
        self._run_id = 0
        self._counts = dict.fromkeys(("stored", "duplicates", "rejected"), 0)

    def _snapshot(self) -> dict:
        return {"state": self._state, "run_id": self._run_id, **self._counts}

    def status(self) -> dict:
        with self._lock:
            return self._snapshot()

    def start(self, speed: float | None, workers: int, batch_size: int) -> dict | None:
        with self._lock:
            if self._state == "running":
                return None
            self._state = "running"
            self._run_id += 1
            self._counts = dict.fromkeys(self._counts, 0)
            started = self._snapshot()
        Thread(target=self._run, args=(speed, workers, batch_size), daemon=True).start()
        return started

    def _report(self, outcome: str) -> None:
        with self._lock:
            self._counts[outcome] += 1

    def _run(self, speed: float | None, workers: int, batch_size: int) -> None:
        try:
            with self.source.open(encoding="utf-8", newline="") as source:
                replay(
                    csv.DictReader(source),
                    partial(post_batch, self.api_url),
                    self._report,
                    speed=speed,
                    workers=workers,
                    batch_size=batch_size,
                )
        except Exception:
            logger.exception("Replay failed")
            state = "failed"
        else:
            state = "completed"
        with self._lock:
            self._state = state


def parse_options(raw: bytes) -> tuple[float | None, int, int]:
    options = json.loads(raw or b"{}")
    if not isinstance(options, dict):
        raise TypeError("Expected a JSON object")
    if unknown := options.keys() - {"speed", "workers", "no_wait", "batch_size"}:
        raise ValueError(f"Unknown option: {min(unknown)}")
    workers = options.get("workers", 4)
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 to 16")
    batch_size = options.get("batch_size", 100)
    if type(batch_size) is not int or not 1 <= batch_size <= 500:
        raise ValueError("batch_size must be an integer from 1 to 500")
    no_wait = options.get("no_wait", False)
    if type(no_wait) is not bool:
        raise ValueError("no_wait must be a boolean")
    speed = options.get("speed", 3600)
    try:
        valid_speed = type(speed) in (int, float) and math.isfinite(speed) and speed > 0
    except OverflowError:
        valid_speed = False
    if not valid_speed:
        raise ValueError("speed must be a finite, positive number")
    return (None if no_wait else float(speed)), workers, batch_size


def handler_for(service: ReplayService) -> type[BaseHTTPRequestHandler]:
    class ReplayHandler(BaseHTTPRequestHandler):
        def send_json(self, status: int, data: dict) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/replay":
                self.send_json(200, service.status())
            else:
                self.send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/replay":
                self.send_json(404, {"detail": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 4096:
                    raise ValueError("Expected at most 4096 bytes of options")
                speed, workers, batch_size = parse_options(self.rfile.read(length))
            except UnicodeError, json.JSONDecodeError:
                self.send_json(400, {"detail": "Invalid JSON"})
                return
            except (TypeError, ValueError) as error:
                self.send_json(400, {"detail": str(error)})
                return
            started = service.start(speed, workers, batch_size)
            if started is None:
                self.send_json(409, {"detail": "Replay already running"})
            else:
                self.send_json(202, started)

    return ReplayHandler


def main() -> None:
    service = ReplayService(Path(os.environ["REPLAY_CSV"]), os.environ["API_URL"])
    with ThreadingHTTPServer(("0.0.0.0", 8001), handler_for(service)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
