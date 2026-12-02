"""The one clock (page 3). Every "now" comes from here, live or fed from history in replay.

This is the only module allowed to read the wall clock. tests/test_clock.py enforces it with grep.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo


class Clock(Protocol):
    """What agents and the loop see."""

    def now(self) -> datetime:
        """Current time, always timezone-aware UTC."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait. Live waits for real; replay just moves time forward."""
        ...


class LiveClock:
    """Wall clock, UTC."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class ReplayClock:
    """Clock fed from history. Same code runs live and in replay; only this differs."""

    def __init__(self, start: datetime) -> None:
        self._now = require_utc(start)

    def now(self) -> datetime:
        return self._now

    def set(self, ts: datetime) -> None:
        ts = require_utc(ts)
        if ts < self._now:
            raise ValueError(f"replay clock cannot go back: {ts} < {self._now}")
        self._now = ts

    async def sleep(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        await asyncio.sleep(0)


def require_utc(ts: datetime) -> datetime:
    """Refuse naive timestamps; normalise aware ones to UTC."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"timestamp without timezone: {ts!r}")
    return ts.astimezone(UTC)


def from_ms(ms: float) -> datetime:
    """Exchange epoch milliseconds to aware UTC."""
    return datetime.fromtimestamp(ms / 1000, UTC)


def to_local(ts: datetime, tz: str) -> datetime:
    """UTC to the owner's local time (config desk.timezone)."""
    return require_utc(ts).astimezone(ZoneInfo(tz))


def perf_ms() -> float:
    """Monotonic milliseconds, for measuring durations only (agent ms, loop lag)."""
    return time.perf_counter() * 1000


def cpu_s() -> float:
    """Process CPU seconds, for the health row."""
    return time.process_time()
