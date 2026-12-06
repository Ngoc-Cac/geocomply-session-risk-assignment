from typing import Literal

import httpx
from pydantic import BaseModel, ValidationError


class ReplayStatus(BaseModel):
    state: Literal["idle", "running", "paused", "completed", "failed"]
    run_id: int
    loop: bool
    paused: bool
    stored: int
    duplicates: int
    rejected: int

    @property
    def active(self) -> bool:
        return self.state in ("running", "paused")


class ReplayError(Exception):
    pass


class ReplayClient:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def status(self) -> ReplayStatus:
        return self._request("GET")

    def start(self, *, loop: bool = False) -> ReplayStatus:
        return self._request("POST", {"loop": loop})

    def set_paused(self, paused: bool) -> ReplayStatus:
        return self._request("PATCH", {"paused": paused})

    def set_loop(self, loop: bool) -> ReplayStatus:
        return self._request("PATCH", {"loop": loop})

    def _request(
        self, method: str, options: dict[str, bool] | None = None
    ) -> ReplayStatus:
        try:
            response = self._client.request(method, "/replay", json=options)
            response.raise_for_status()
            return ReplayStatus.model_validate_json(response.content)
        except httpx.RequestError as error:
            raise ReplayError("Replayer unavailable.") from error
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 409:
                message = (
                    "A replay is already active."
                    if method == "POST"
                    else "No replay is active."
                )
            else:
                message = f"Replay API returned HTTP {status}."
            raise ReplayError(message) from error
        except ValidationError as error:
            raise ReplayError("Unexpected response from the replay API.") from error
