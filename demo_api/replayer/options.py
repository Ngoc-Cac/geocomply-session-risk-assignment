from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReplayStartOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed: float = Field(3600.0, gt=0, allow_inf_nan=False)
    workers: int = Field(4, ge=1, le=16)
    batch_event: bool = False
    loop: bool = False
    no_wait: bool = False

    def resolved_speed(self) -> float | None:
        return None if self.no_wait else self.speed


class ReplayControlOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paused: bool | None = None
    loop: bool | None = None

    @model_validator(mode="after")
    def require_change(self):
        if self.paused is None and self.loop is None:
            raise ValueError("Expected paused and/or loop")
        return self
