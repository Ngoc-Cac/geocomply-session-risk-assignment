from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SessionEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: str = Field(min_length=1)
    account_id: str = Field(min_length=1)


class Receipt(BaseModel):
    id: int
    session_id: str
    account_id: str
    received_at: datetime
