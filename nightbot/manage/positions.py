"""Step 15: position state and exit signals. Step 6 adds the exit flags other agents raise (whale dump)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import structlog

log = structlog.get_logger(agent="10 Positions")


@dataclass(frozen=True)
class ExitFlag:
    coin: str
    reason: str
    ts: datetime


@dataclass
class ExitFlags:
    """Exit requests waiting for position management. The newest flag per coin wins until taken."""

    flags: dict[str, ExitFlag] = field(default_factory=dict)

    def raise_flag(self, coin: str, reason: str, now: datetime) -> None:
        self.flags[coin] = ExitFlag(coin, reason, now)
        log.warning("exit flag", coin=coin, reason=reason)

    def take(self, coin: str) -> ExitFlag | None:
        return self.flags.pop(coin, None)

    def pending(self) -> list[ExitFlag]:
        return sorted(self.flags.values(), key=lambda f: f.ts)
