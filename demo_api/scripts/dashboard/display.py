import curses
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from .database import SESSION_COLUMNS, SessionSnapshot, SessionView
from .filters import SessionFilters, parse_probability, parse_verdict
from .replay_client import ReplayStatus

_ASSETS = Path(__file__).with_name("assets")


def _format_row(values: Sequence[str], widths: tuple[int, ...]) -> str:
    cells = (" ".join(value.split()) for value in values)
    return " ".join(
        value[:width].ljust(width) for value, width in zip(cells, widths, strict=True)
    )


def _clip_session_id(value: str, width: int) -> str:
    if len(value) <= width:
        return value
    tail = min(6, (width - 2) // 2)
    return f"{value[: width - tail - 2]}..{value[-tail:]}"


class DashboardDisplay:
    def __init__(self, screen: curses.window) -> None:
        self.screen = screen
        self._display = (_ASSETS / "display.txt").read_text(encoding="utf-8")
        self._panel = (_ASSETS / "replay_panel.txt").read_text(encoding="utf-8")
        self._filter_menu = (
            (_ASSETS / "filter_menu.txt").read_text(encoding="utf-8").strip()
        )
        self._first_row = len(self._display.partition("{rows}")[0].splitlines())
        self._panel_height = len(self._panel.splitlines())
        self.non_clear_style = curses.A_BOLD
        with suppress(curses.error):
            curses.curs_set(0)
        if curses.has_colors():
            background = curses.COLOR_BLACK
            with suppress(curses.error):
                curses.use_default_colors()
                background = -1
            with suppress(curses.error):
                curses.init_pair(1, curses.COLOR_RED, background)
                self.non_clear_style = curses.color_pair(1)

    def row_limit(self, show_replay: bool) -> int:
        height, _width = self.screen.getmaxyx()
        reserved = self._panel_height if show_replay else 0
        return max(0, height - self._first_row - 1 - reserved)

    def line(self, row: int, text: str, style: int = 0) -> None:
        height, width = self.screen.getmaxyx()
        if 0 <= row < height and width > 1:
            self.screen.addnstr(row, 0, text.ljust(width - 1), width - 1, style)

    def draw(
        self,
        view: SessionView,
        snapshot: SessionSnapshot,
        filters: SessionFilters,
        interval: float,
        replay_panel: ReplayStatus | str | None,
        message: str,
    ) -> None:
        self.screen.erase()
        height, width = self.screen.getmaxyx()
        limit = self.row_limit(replay_panel is not None)
        visible = snapshot.rows[:limit]
        average = snapshot.totals.get("avg_probability")
        probability_filter = "all"
        if (probability := filters.probability) is not None:
            probability_filter = f"{probability.operator} {probability.value:g}"

        id_width = max(10, min(24, (width - 45) // 2))
        widths = (19, id_width, id_width, 11, 10)
        rows = []
        styles = {0: curses.A_REVERSE, self._first_row - 1: curses.A_BOLD}
        for index, row in enumerate(visible, start=self._first_row):
            probability = row["probability"]
            received_at = row["received_at"].astimezone(UTC)
            values = (
                received_at.strftime("%Y-%m-%d %H:%M:%S"),
                _clip_session_id(row["session_id"], id_width),
                row["account_id"],
                "-" if probability is None else f"{probability:.6g}",
                row["verdict"],
            )
            rows.append(_format_row(values, widths))
            if row["verdict"] != "clear":
                styles[index] = self.non_clear_style
        rows.extend([""] * (limit - len(rows)))

        panel = ""
        if replay_panel is not None:
            panel_start = height - 1 - self._panel_height
            if panel_start < self._first_row:
                message = "Resize the terminal to show replay controls."
            else:
                panel = self._format_panel(replay_panel)
                styles[panel_start] = curses.A_REVERSE

        message = snapshot.error or message
        if message:
            styles[height - 1] = curses.A_REVERSE
        content = self._display.format(
            view=view.title(),
            interval=interval,
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            scored=snapshot.totals.get("scored", "-"),
            unscored=snapshot.totals.get("unscored", "-"),
            suspicious=snapshot.totals.get("suspicious", "-"),
            clear=snapshot.totals.get("clear", "-"),
            average=f"{average:.4f}" if average is not None else "-",
            verdict_filter=filters.verdict or "all",
            probability_filter=probability_filter,
            first=snapshot.offset + 1 if visible else 0,
            last=snapshot.offset + len(visible) if visible else 0,
            matching=snapshot.matching_count,
            mode="Browsing" if snapshot.offset else "Live",
            columns=_format_row(SESSION_COLUMNS, widths),
            rows="".join(row + "\n" for row in rows),
            replay_panel=panel,
            message=message,
        )
        for index, line in enumerate(content.splitlines()):
            self.line(index, line, styles.get(index, 0))
        self.screen.refresh()

    def _format_panel(self, panel: ReplayStatus | str) -> str:
        if isinstance(panel, str):
            return self._panel.format(
                state=panel,
                run_id="-",
                loop="-",
                stored="-",
                duplicates="-",
                rejected="-",
            )
        fields = panel.model_dump() | {
            "state": panel.state.title(),
            "loop": "on" if panel.loop else "off",
        }
        return self._panel.format_map(fields)

    def edit_filter(
        self, view: SessionView, selections: dict[SessionView, SessionFilters]
    ) -> tuple[bool, str]:
        self.screen.timeout(-1)
        self._prompt(self._filter_menu)
        key = self.screen.getch()
        if key in (ord("x"), ord("X")):
            for filters in selections.values():
                filters.verdict = None
                filters.probability = None
            return True, "Filters cleared."

        filters = selections[view]
        try:
            if key in (ord("d"), ord("D")):
                if view == "unscored":
                    return False, "Probability is only available in the Scored view."
                text = self._read_filter("Probability (e.g. >= 0.85; blank clears): ")
                if text is not None:
                    filters.probability = parse_probability(text)
                    return True, ""
            elif key in (ord("e"), ord("E")):
                text = self._read_filter(
                    "Verdict (clear, suspicious, invalid; blank clears): "
                )
                if text is not None:
                    filters.verdict = parse_verdict(text)
                    return True, ""
            elif key != 27:
                return False, "Use D (probability), E (verdict), or X (clear all)."
        except ValueError as error:
            return False, str(error)
        return False, ""

    def _prompt(self, text: str) -> None:
        height, _width = self.screen.getmaxyx()
        self.line(height - 1, text, curses.A_REVERSE)
        self.screen.refresh()

    def _read_filter(self, prompt: str) -> str | None:
        text = ""
        while True:
            self._prompt(prompt + text)
            key = self.screen.getch()
            if key in (ord("\n"), ord("\r"), curses.KEY_ENTER):
                return text
            if key == 27:
                return None
            if key in (curses.KEY_BACKSPACE, 8, 127):
                text = text[:-1]
            elif 32 <= key <= 126:
                text += chr(key)
