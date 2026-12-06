# Session risk demo

A small end-to-end demo for the `session-risk` package: replay recorded sessions
through a FastAPI scoring service, store the verdicts in PostgreSQL. This
service is deployed using the baseline Logistic Regression model.

There is also a TUI watcher to inspect the results in a terminal.

```text
stream_sessions.csv -> replay -> POST /sessions -> model -> PostgreSQL <--> TUI Dashboard
```

## Prerequisite

- Docker with Compose.
- `uv` for the watch script.
- cd to `demo_api/` and run the commands below.

For manual setup, create the demo environment file and set a database password
if `.env` does not already exist. The root `make demo` target handles this
automatically:

```sh
cp .env.spec .env
# edit .env and set POSTGRES_PASSWORD
```

`API_PORT`, `REPLAY_PORT`, and `DB_PORT` can also be overridden in `.env`. **All
published ports bind to localhost**.

## Quickstart

### 1. Start the stack

Start PostgreSQL and the scoring API:

```sh
docker compose up -d --build --wait
```

Check it is ready:

```sh
curl -fsS http://127.0.0.1:8080/health
# {"status":"ok"}
```

See the [scoring API reference](../docs/demo/scoring-api.md) for the available
endpoints.

### 2. Send a session

`POST /sessions` accepts one session object or a JSON list. A scorable row needs
the raw columns used by `session-risk`:

```sh
curl -fsS -X POST http://127.0.0.1:8080/sessions \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "demo-001",
    "account_id": "acct-001",
    "event_ts": "2026-09-01T01:00:00Z",
    "handshake_ms": "24",
    "step_ratio": "0.21",
    "sensor_consistency": "",
    "retry_count": "0",
    "granted_permissions": "camera;location",
    "sensor_payload": "{\"accel\": {\"var\": 0.1, \"n\": 10}}"
  }'
```

Good to know:

- `sensor_payload` must be a JSON-encoded **string**, not a nested object.
- `session_id` is the idempotency key. Re-posting the same id returns `200` with
  `duplicates: 1`.
- Rows the model cannot score (for example malformed `sensor_payload`) are still
  accepted and stored in `session_events_unscored`; they are counted in
  `unscored`.

Example response:

```json
{
  "message": "Received successfully",
  "received": 1,
  "stored": 1,
  "duplicates": 0,
  "unscored": 0
}
```

### 3. Replay the recorded stream

Add the replay overlay and start the control service:

```sh
docker compose -f compose.yml -f compose.replay.yml up -d --build --wait replay
```

The overlay replays `../asset/data/stream_sessions.csv`.

Trigger a full replay without pacing:

```sh
curl -fsS -X POST http://127.0.0.1:8081/replay \
  -H 'Content-Type: application/json' -d '{"no_wait":true}'
```

See the [demo replay API reference](../docs/demo/replay-api.md) for replay
options and commands to check progress, pause, resume, or turn off looping.

Stop only the replayer:

```sh
docker compose -f compose.yml -f compose.replay.yml stop replay
```

### 4. Watch the results

Run the dashboard on the host from `demo_api/`. It reads `.env` from the
working directory and polls PostgreSQL once per second:

```sh
uv run --locked python -m scripts.dashboard.main
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--db` | `DATABASE_URL`, or local PostgreSQL using `DB_PORT` and `POSTGRES_PASSWORD` | PostgreSQL connection string |
| `--replay-url` | `REPLAY_URL` or `http://127.0.0.1:$REPLAY_PORT` (port `8081` by default) | Replay control server |
| `--interval` | `$WATCH_INTERVAL` or `1.0` | Refresh interval in seconds |

Environment variables take precedence over `.env`, and command-line flags
override both.

| Key | Action |
| --- | --- |
| `Tab` | Switch between scored and unscored sessions |
| `j` / Down, `k` / Up, mouse wheel | Scroll matching sessions; return to the top to follow live arrivals |
| `F`, then `D` or `E` | Filter by probability (`D`) or verdict (`E`). Submit a blank value to clear that filter. |
| `F`, then `X` | Clear filters in both views and return to the newest rows |
| `R` | Open or close the replay panel |
| `S` in the replay panel | Start one paced pass |
| `L` in the replay panel | Start a loop or toggle looping for the active run |
| `P` in the replay panel | Pause or resume |
| `Q` | Quit |

For probability, enter a comparison such as `>= 0.85`, `leq 0.10`, or
`neq 0.5`. The dashboard also accepts `eq`, `geq`, `<`, `>`, `!=`, and `<>`.
Verdicts match `clear`, `suspicious`, or `invalid`.

## Logs

```sh
# Logs
docker compose logs -f api
docker compose -f compose.yml -f compose.replay.yml logs -f replay
```

## Stopping the stack

```sh
# Stop the whole stack
docker compose -f compose.yml -f compose.replay.yml down

# Reset the database (deletes demo data)
docker compose -f compose.yml -f compose.replay.yml down --volumes
```
