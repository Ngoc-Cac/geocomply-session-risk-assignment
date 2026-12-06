import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from .api import create_router
from .service import ReplayService


def create_app() -> FastAPI:
    service = ReplayService(Path(os.environ["REPLAY_CSV"]), os.environ["API_URL"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await service.close()

    app = FastAPI(title="Session replay control", lifespan=lifespan)
    app.include_router(create_router(service))
    return app
