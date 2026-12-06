import argparse
import curses
import math
from contextlib import suppress
from pathlib import Path

import httpx

from .database import DashboardDatabase, SessionSnapshot, SessionView
from .display import DashboardDisplay
from .filters import SessionFilters
from .replay_client import ReplayClient, ReplayError, ReplayStatus
from .settings import database_conninfo, load_settings

_WHEEL_UP = getattr(curses, "BUTTON4_PRESSED", 0)
_WHEEL_DOWN = getattr(curses, "BUTTON5_PRESSED", 0)


def _scroll_delta(key: int) -> int:
    if key in (curses.KEY_DOWN, ord("j")):
        return 1
    if key in (curses.KEY_UP, ord("k")):
        return -1
    if key == curses.KEY_MOUSE:
        with suppress(curses.error):
            *_, buttons = curses.getmouse()
            return int(bool(buttons & _WHEEL_DOWN)) - int(bool(buttons & _WHEEL_UP))
    return 0


def _control_replay(client: ReplayClient, status: ReplayStatus, key: str) -> None:
    if key == "s":
        client.start()
    elif key == "l":
        if status.active:
            client.set_loop(not status.loop)
        else:
            client.start(loop=True)
    elif key == "p":
        if not status.active:
            raise ReplayError("Start a replay before pausing it.")
        client.set_paused(not status.paused)


def run(
    screen: curses.window,
    database: DashboardDatabase,
    replay: ReplayClient,
    interval: float,
) -> None:
    display = DashboardDisplay(screen)
    with suppress(curses.error):
        curses.mousemask(_WHEEL_UP | _WHEEL_DOWN)
    view: SessionView = "scored"
    filters: dict[SessionView, SessionFilters] = {
        "scored": SessionFilters(),
        "unscored": SessionFilters(),
    }
    show_replay = False
    timeout = max(1, int(interval * 1000))
    message = ""
    offset = 0
    through_id: int | None = None
    cached: SessionSnapshot | None = None
    cached_limit = 0
    while True:
        limit = display.row_limit(show_replay)
        if offset == 0 or limit != cached_limit:
            cached = None
        snapshot = database.fetch(
            view,
            filters[view],
            limit,
            offset=offset,
            through_id=through_id,
            cached=cached,
        )
        if snapshot.error is None:
            offset = snapshot.offset
            if offset:
                cached, cached_limit = snapshot, limit
            else:
                through_id = None
        panel = None
        if show_replay:
            try:
                panel = replay.status()
            except ReplayError as error:
                panel = str(error)
        display.draw(view, snapshot, filters[view], interval, panel, message)
        screen.timeout(timeout)
        key = screen.getch()
        if key == -1:
            continue
        message = ""
        delta = _scroll_delta(key)
        if delta:
            if snapshot.error is None and limit:
                last_page_start = max(0, snapshot.matching_count - limit)
                new_offset = min(last_page_start, max(0, offset + delta))
                if new_offset != offset:
                    through_id = (
                        (through_id or snapshot.high_water_id) if new_offset else None
                    )
                    offset, cached = new_offset, None
            continue
        action = chr(key).lower() if key < 128 else ""
        reset_scroll = False
        if action == "q":
            return
        if action == "\t":
            view = "unscored" if view == "scored" else "scored"
            reset_scroll = True
        elif action == "f":
            reset_scroll, message = display.edit_filter(view, filters)
        elif action == "r":
            show_replay = not show_replay
        elif action in ("s", "p", "l") and isinstance(panel, ReplayStatus):
            try:
                _control_replay(replay, panel, action)
            except ReplayError as error:
                message = str(error)
        if reset_scroll:
            offset, through_id, cached = 0, None, None


def parse_args(
    argv: list[str] | None = None, env_file: Path = Path(".env")
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch session events in Postgres and control replay."
    )
    parser.add_argument("--interval", type=float, help="Refresh interval in seconds.")
    parser.add_argument("--db", help="Override the PostgreSQL connection string.")
    parser.add_argument("--replay-url", help="Override the replay control base URL.")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(env_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.interval is None:
        try:
            args.interval = float(settings.get("WATCH_INTERVAL", "1.0"))
        except ValueError:
            parser.error("WATCH_INTERVAL must be a number.")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    if args.db is None:
        args.db = database_conninfo(settings)
    if args.replay_url is None:
        port = settings.get("REPLAY_PORT") or "8081"
        args.replay_url = settings.get("REPLAY_URL") or f"http://127.0.0.1:{port}"
    return args


def main() -> None:
    args = parse_args()
    database = DashboardDatabase(args.db)
    with httpx.Client(base_url=args.replay_url, timeout=0.5) as client:
        curses.wrapper(run, database, ReplayClient(client), args.interval)


if __name__ == "__main__":
    main()
