from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import psycopg
from psycopg.rows import dict_row

from .filters import SessionFilters

type SessionView = Literal["scored", "unscored"]
SESSION_COLUMNS = ("received_at", "session_id", "account_id", "probability", "verdict")


@dataclass(frozen=True)
class SessionSnapshot:
    totals: dict
    rows: list[dict]
    error: str | None = None
    matching_count: int = 0
    offset: int = 0
    high_water_id: int | None = None


class DashboardDatabase:
    def __init__(self, conninfo: str) -> None:
        self.conninfo = conninfo
        assets = Path(__file__).with_name("assets")
        self._totals = (assets / "totals.sql").read_text(encoding="utf-8")
        page = (assets / "page.sql").read_text(encoding="utf-8")
        self._queries = {
            view: page.format(
                filtered=(assets / f"{view}.sql").read_text(encoding="utf-8")
            )
            for view in ("scored", "unscored")
        }

    def fetch(
        self,
        view: SessionView,
        filters: SessionFilters,
        limit: int,
        *,
        offset: int = 0,
        through_id: int | None = None,
        cached: SessionSnapshot | None = None,
    ) -> SessionSnapshot:
        probability = filters.probability
        params = {
            "verdict": filters.verdict,
            "operator": probability.operator if probability else None,
            "probability": probability.value if probability else None,
            "limit": limit,
            "offset": offset,
            "through_id": through_id,
        }
        try:
            with psycopg.connect(
                self.conninfo, connect_timeout=2, row_factory=dict_row
            ) as connection:
                totals = connection.execute(self._totals).fetchone() or {}
                if cached is not None:
                    return replace(cached, totals=totals, error=None)
                records = connection.execute(self._queries[view], params).fetchall()
        except psycopg.Error as error:
            detail = str(error).partition("\n")[0]
            snapshot = cached if cached is not None else SessionSnapshot({}, [])
            return replace(
                snapshot, totals={}, error=f"{type(error).__name__}: {detail}"
            )
        metadata = records[0]
        return SessionSnapshot(
            totals,
            [
                {column: row[column] for column in SESSION_COLUMNS}
                for row in records
                if row["session_id"] is not None
            ],
            matching_count=metadata["matching_count"],
            offset=metadata["page_offset"],
            high_water_id=metadata["high_water_id"],
        )
