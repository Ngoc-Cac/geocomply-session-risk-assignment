# Session scoring API

The scoring API receives and stores session events. For local setup, see the
[scoring API quickstart](../../demo_api/README.md#1-start-the-stack).

The local base URL is `http://127.0.0.1:8080`. The server publishes interactive
documentation at `/docs` and its OpenAPI schema at `/openapi.json`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | API and database readiness |
| `POST` | `/sessions` | Score and store one session or a list |

## `GET /health`

Returns `200 {"status":"ok"}` when the API can reach the database, or
`503 {"detail":"Database unavailable"}` when it cannot.

## `POST /sessions`

Request body: one session object or a JSON list. `session_id` and `account_id`
are required. A row is scored when it also contains the raw session columns
shown in the [send a session quickstart](../../demo_api/README.md#2-send-a-session).
Rows with missing or malformed scoring fields are stored as unscored.

| Response field | Meaning |
| --- | --- |
| `message` | Fixed acknowledgement |
| `received` | Rows in the request |
| `stored` | Rows newly written, scored or unscored |
| `duplicates` | Rows whose `session_id` already existed |
| `unscored` | Rows that resolve to `session_events_unscored` |

| Code | Meaning |
| --- | --- |
| `201` | At least one row was stored |
| `200` | Nothing new was stored (duplicates received) |
| `422` | Body does not match the request schema |
