from typing import Annotated

from fastapi import APIRouter, Query, Response

from .models import Receipt, SessionEvent
from .store import SessionStore


def create_router(store: SessionStore) -> APIRouter:
    router = APIRouter(prefix="/sessions")

    @router.post("", status_code=201, responses={200: {"model": Receipt}})
    def receive_session(event: SessionEvent, response: Response) -> Receipt:
        receipt, created = store.receive(event)
        if not created:
            response.status_code = 200
        return receipt

    @router.get("")
    def list_sessions(after: Annotated[int, Query(ge=0)] = 0) -> list[Receipt]:
        return store.list_after(after)

    return router
