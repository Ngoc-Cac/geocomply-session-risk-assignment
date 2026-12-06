# Demo replay API

The optional replay server simulates incoming traffic by sending recorded
sessions to the [scoring API](scoring-api.md). See the
[replay quickstart](../../demo_api/README.md#3-replay-the-recorded-stream)
to start it with the Compose overlay.

The local base URL is `http://127.0.0.1:8081`. The server publishes interactive
documentation at `/docs` and its OpenAPI schema at `/openapi.json`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/replay` | Current replay status |
| `POST` | `/replay` | Start a replay |
| `PATCH` | `/replay` | Pause, resume, or change looping |

## `GET /replay`

Poll the current run:

```sh
curl -fsS http://127.0.0.1:8081/replay
```

| Field | Meaning |
| --- | --- |
| `state` | `idle`, `running`, `paused`, `completed`, or `failed` |
| `run_id` | Increments on each start |
| `loop` | Whether the run restarts at the end |
| `paused` | Whether dispatch is paused |
| `stored` | Rows stored by this run |
| `duplicates` | Duplicate rows seen by this run |
| `rejected` | Rows reported as unscored or rejected by the scoring API |

## `POST /replay`

Starts a replay. Returns `202` with the run status or `409` if a run is
already `running` or `paused`. The request body is optional.

| Field | Default | Meaning |
| --- | --- | --- |
| `speed` | `3600` | Recorded seconds per real second. `3600` sends one recorded hour per real second. |
| `no_wait` | `false` | Ignore `event_ts` pacing and send as fast as the API accepts. |
| `workers` | `4` | Maximum in-flight HTTP requests, `1`–`16`. |
| `batch_event` | `false` | Group consecutive rows spanning at most 30 recorded seconds, up to 100 per request. Rows without a valid timestamp are sent individually. |
| `loop` | `false` | Start a new CSV pass when the current pass finishes. |

## `PATCH /replay`

Body must contain `paused`, `loop`, or both. Returns `200` with the updated
status, or `409` if no run is active. Pausing freezes replay time and holds
new requests while in-flight requests finish. Resuming continues the same pass
with the remaining delay. `loop: false` lets the current pass finish and then stop.

```sh
# Pause
curl -fsS -X PATCH http://127.0.0.1:8081/replay \
  -H 'Content-Type: application/json' -d '{"paused":true}'

# Resume
curl -fsS -X PATCH http://127.0.0.1:8081/replay \
  -H 'Content-Type: application/json' -d '{"paused":false}'

# Finish the current pass and stop looping
curl -fsS -X PATCH http://127.0.0.1:8081/replay \
  -H 'Content-Type: application/json' -d '{"loop":false}'
```
