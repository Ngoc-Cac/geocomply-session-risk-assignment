import os
import re
import shlex
from pathlib import Path

from psycopg.conninfo import make_conninfo

_SETTINGS = {
    "DATABASE_URL",
    "DB_PORT",
    "POSTGRES_PASSWORD",
    "REPLAY_PORT",
    "REPLAY_URL",
    "WATCH_INTERVAL",
}


def load_settings(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return dict(os.environ)

    settings = {}
    for line in lines:
        name, separator, raw_value = line.partition("=")
        name = name.strip().removeprefix("export ").strip()
        if not separator or name not in _SETTINGS:
            continue

        value = raw_value.strip()
        if value.startswith(("'", '"')):
            try:
                values = shlex.split(value, comments=True)
            except ValueError as error:
                raise ValueError(f"{path.name}: invalid quoting for {name}") from error
            if len(values) != 1:
                raise ValueError(f"{path.name}: expected one value for {name}")
            settings[name] = values[0]
        else:
            settings[name] = re.split(r"\s+#", raw_value, maxsplit=1)[0].strip()

    return settings | dict(os.environ)


def database_conninfo(settings: dict[str, str]) -> str:
    return settings.get("DATABASE_URL") or make_conninfo(
        host="127.0.0.1",
        port=settings.get("DB_PORT") or "5432",
        dbname="session_risk",
        user="session_risk",
        password=settings.get("POSTGRES_PASSWORD"),
    )
