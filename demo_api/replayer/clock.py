import asyncio
from time import monotonic
from typing import Protocol


class Clock(Protocol):
    """Read and wait on the same replay timebase."""

    def now(self) -> float: ...

    async def wait_until(self, deadline: float) -> None: ...


class ReplayClock:
    """Keep event-time delays on a clock that freezes while replay is paused."""

    def __init__(self) -> None:
        self._resumed = asyncio.Event()
        self._resumed.set()
        self._paused_at: float | None = None
        self._paused_seconds = 0.0

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    def set_paused(self, paused: bool) -> None:
        if paused and self._paused_at is None:
            self._paused_at = monotonic()
            self._resumed.clear()
        elif not paused and self._paused_at is not None:
            self._paused_seconds += monotonic() - self._paused_at
            self._paused_at = None
            self._resumed.set()

    def now(self) -> float:
        wall_time = monotonic() if self._paused_at is None else self._paused_at
        return wall_time - self._paused_seconds

    async def wait_until(self, deadline: float) -> None:
        while True:
            if self.paused:
                await self._resumed.wait()
                continue
            remaining = deadline - self.now()
            if remaining <= 0:
                return
            await asyncio.sleep(remaining)
