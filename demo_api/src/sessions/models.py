from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SessionEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: str = Field(min_length=1)
    account_id: str = Field(min_length=1)


class StoredEvent(BaseModel):
    id: int
    session_id: str
    account_id: str
    received_at: datetime
    risk_probability: float | None
    verdict: str
    model_version: str
    error: str | None = None


class IngestResponse(BaseModel):
    message: str = "Received successfully"
    received: int
    stored: int
    duplicates: int
    unscored: int


class ScoreResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    risk_probability: float | None
    verdict: str
    model_version: str
    error: str | None = None
