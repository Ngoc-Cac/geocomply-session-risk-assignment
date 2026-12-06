from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .models import ScoreResult, SessionEvent, StoredEvent


class SessionStore:
    def __init__(self, sql_dir: Path):
        self.queries = {
            name: (sql_dir / f"{name}.sql").read_text(encoding="utf-8")
            for name in (
                "health",
                "lock_session",
                "find_scored_event",
                "find_unscored_event",
                "insert_scored_event",
                "insert_unscored_event",
            )
        }

    def check_ready(self) -> None:
        with psycopg.connect(connect_timeout=2) as connection:
            connection.execute(self.queries["health"])

    def receive_many(
        self, items: list[tuple[SessionEvent, ScoreResult]]
    ) -> list[tuple[StoredEvent, bool]]:
        with (
            psycopg.connect(connect_timeout=2, row_factory=dict_row) as connection,
            connection.transaction(),
        ):
            return [
                self._receive_one(connection, event, score) for event, score in items
            ]

    def _receive_one(
        self, connection: psycopg.Connection, event: SessionEvent, score: ScoreResult
    ) -> tuple[StoredEvent, bool]:
        # Serialize same-session writes so idempotency checks see committed rows.
        connection.execute(self.queries["lock_session"], (event.session_id,))
        row = self._find(connection, event.session_id)
        if row is not None:
            return StoredEvent.model_validate(row), False

        row = self._insert(connection, event, score)
        if row is None:
            row = self._find(connection, event.session_id)
            return StoredEvent.model_validate(row), False
        return StoredEvent.model_validate(row), True

    def _find(self, connection: psycopg.Connection, session_id: str) -> dict | None:
        return (
            connection.execute(
                self.queries["find_scored_event"], (session_id,)
            ).fetchone()
            or connection.execute(
                self.queries["find_unscored_event"], (session_id,)
            ).fetchone()
        )

    def _insert(
        self, connection: psycopg.Connection, event: SessionEvent, score: ScoreResult
    ) -> dict | None:
        payload = Jsonb(event.model_dump(mode="json"))
        if score.error is None:
            return connection.execute(
                self.queries["insert_scored_event"],
                (
                    event.session_id,
                    event.account_id,
                    score.risk_probability,
                    score.verdict,
                    score.model_version,
                    payload,
                ),
            ).fetchone()
        return connection.execute(
            self.queries["insert_unscored_event"],
            (
                event.session_id,
                event.account_id,
                score.error,
                score.model_version,
                payload,
            ),
        ).fetchone()
