from fastapi import APIRouter, HTTPException

from .options import ReplayControlOptions, ReplayStartOptions
from .service import ReplayService


def create_router(service: ReplayService) -> APIRouter:
    router = APIRouter(prefix="/replay")

    @router.get("")
    async def get_replay() -> dict:
        return service.status()

    @router.post("", status_code=202)
    async def start_replay(options: ReplayStartOptions | None = None) -> dict:
        started = service.start(options or ReplayStartOptions())
        if started is None:
            raise HTTPException(status_code=409, detail="Replay already running")
        return started

    @router.patch("")
    async def control_replay(options: ReplayControlOptions) -> dict:
        updated = service.control(options)
        if updated is None:
            raise HTTPException(status_code=409, detail="No active replay")
        return updated

    return router
