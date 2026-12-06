import os
from pathlib import Path

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from session_risk.inference import load_predictor
from sessions.routes import create_router
from sessions.scoring import Scorer
from sessions.store import SessionStore


def create_app() -> FastAPI:
    app = FastAPI(title="Session risk demo API")
    assets_dir = Path(__file__).resolve().parents[1] / "assets"

    store = SessionStore(assets_dir / "sql")
    scorer = Scorer(
        load_predictor(
            Path(os.environ.get("MODEL_PATH", assets_dir / "model" / "baseline.json"))
        ),
        model_version=os.environ.get("MODEL_VERSION", "baseline-v0.1.1"),
        threshold=float(os.environ.get("RISK_THRESHOLD", "0.5")),
    )
    app.state.scorer = scorer
    app.include_router(create_router(store, scorer))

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
