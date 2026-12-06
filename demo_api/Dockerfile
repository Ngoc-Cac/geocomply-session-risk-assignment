FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.14-slim AS base

# Keep Python logs unbuffered so Docker/Compose shows them immediately.
ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

FROM base AS builder

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates
COPY --from=uv /uv /bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

FROM base AS runtime

COPY --from=builder /app/.venv /app/.venv
COPY src ./src
COPY assets ./assets
COPY replayer ./replayer
CMD ["uvicorn", "--app-dir", "src", "server:create_app", "--factory", "--host", "0.0.0.0"]
