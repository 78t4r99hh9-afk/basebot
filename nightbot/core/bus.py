"""In-process event queue (page 3). Data writes events, the loop reads them. Agents never subscribe."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from core.clock import require_utc

Kind = Literal["candle", "book", "whale", "ws_down", "ws_up", "stale", "fresh", "bad_tick"]


@dataclass(frozen=True)
class Event:
    """One thing that happened, stamped by the clock, with its source."""

    kind: Kind
    coin: str
    ts: datetime
    source: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", require_utc(self.ts))


class Bus:
    """FIFO queue. publish() from data, drain() from the loop."""

    def __init__(self) -> None:
        self._q: deque[Event] = deque()

    def publish(self, event: Event) -> None:
        self._q.append(event)

    def drain(self, limit: int | None = None) -> list[Event]:
        """Take up to `limit` events (all if None), oldest first."""
        n = len(self._q) if limit is None else min(limit, len(self._q))
        return [self._q.popleft() for _ in range(n)]

    def __len__(self) -> int:
        return len(self._q)
