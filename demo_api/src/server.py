from pathlib import Path

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sessions.routes import create_router
from sessions.store import SessionStore


def create_app() -> FastAPI:
    app = FastAPI(title="Session replay demo")
    sql_dir = Path(__file__).resolve().parents[1] / "assets" / "sql"
    store = SessionStore(sql_dir)
    app.include_router(create_router(store))

    @app.exception_handler(psycopg.OperationalError)
    async def database_unavailable(
        _request: Request, _error: psycopg.OperationalError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    @app.get("/health")
    def health() -> dict[str, str]:
        store.check_ready()
        return {"status": "ok"}

    return app
