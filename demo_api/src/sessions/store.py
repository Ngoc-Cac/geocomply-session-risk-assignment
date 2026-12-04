from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .models import Receipt, SessionEvent


class SessionStore:
    def __init__(self, sql_dir: Path):
        self.queries = {
            name: (sql_dir / f"{name}.sql").read_text(encoding="utf-8")
            for name in (
                "health",
                "lock_receipts",
                "insert_event",
                "find_receipt",
                "list_receipts",
            )
        }

    def check_ready(self) -> None:
        with psycopg.connect(connect_timeout=2) as connection:
            connection.execute(self.queries["health"])

    def receive(self, event: SessionEvent) -> tuple[Receipt, bool]:
        with psycopg.connect(connect_timeout=2, row_factory=dict_row) as connection:
            # Allocate receipt IDs in commit order so a watcher cannot skip a receipt.
            connection.execute(self.queries["lock_receipts"])
            row = connection.execute(
                self.queries["insert_event"],
                (
                    event.session_id,
                    event.account_id,
                    Jsonb(event.model_dump(mode="json")),
                ),
            ).fetchone()
            created = row is not None
            if row is None:
                row = connection.execute(
                    self.queries["find_receipt"], (event.session_id,)
                ).fetchone()
        return Receipt.model_validate(row), created

    def list_after(self, after: int) -> list[Receipt]:
        with psycopg.connect(connect_timeout=2, row_factory=dict_row) as connection:
            rows = connection.execute(
                self.queries["list_receipts"], (after,)
            ).fetchall()
        return [Receipt.model_validate(row) for row in rows]
