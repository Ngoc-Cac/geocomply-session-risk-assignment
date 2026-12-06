from typing import Annotated

from fastapi import APIRouter, Body, Response

from .models import IngestResponse, SessionEvent
from .scoring import Scorer
from .store import SessionStore


def create_router(store: SessionStore, scorer: Scorer) -> APIRouter:
    router = APIRouter(prefix="/sessions")

    @router.post("", status_code=201, responses={200: {"model": IngestResponse}})
    def receive_sessions(
        response: Response,
        body: Annotated[SessionEvent | list[SessionEvent], Body()],
    ) -> IngestResponse:
        batch = body if isinstance(body, list) else [body]
        scored = [
            (event, scorer.score(event.model_dump(mode="json"))) for event in batch
        ]
        records = store.receive_many(scored)

        stored = sum(1 for _, created in records if created)
        unscored = sum(1 for record, _ in records if record.error is not None)
        if stored == 0:
            response.status_code = 200
        return IngestResponse(
            received=len(records),
            stored=stored,
            duplicates=len(records) - stored,
            unscored=unscored,
        )

    return router
