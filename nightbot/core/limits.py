"""Limits per night (page 4). Counts entries, watches the night's loss and the loss streak."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from core.clock import to_local
from core.config import Config


@dataclass
class NightLimits:
    """One per night. entry_block() says why a new entry is not allowed, or None."""

    max_entries: int
    max_open: int
    max_same_coin: int
    loss_pct: float
    streak_n: int
    streak_pause: timedelta
    streak_mult: float
    equity_start: float
    tz: str = "UTC"
    entries: int = 0
    per_coin: Counter[str] = field(default_factory=Counter)
    streak: int = 0
    paused_until: datetime | None = None
    streak_cut: bool = False
    loss_hit: bool = False

    @classmethod
    def from_config(cls, cfg: Config, equity_start: float) -> NightLimits:
        g = cfg.get
        return cls(max_entries=g("limits.max_entries_per_night"), max_open=g("limits.max_open"),
                   max_same_coin=g("limits.max_entries_same_coin"), loss_pct=g("limits.night_loss_pct"),
                   streak_n=g("limits.loss_streak"),
                   streak_pause=timedelta(minutes=g("limits.loss_streak_pause_min")),
                   streak_mult=g("limits.loss_streak_size_mult"), equity_start=equity_start,
                   tz=g("desk.timezone"))

    def night_block(self, now: datetime, equity_now: float) -> str | None:
        """Blocks that apply to every coin."""
        floor = self.equity_start * (1 - self.loss_pct / 100)
        if self.loss_hit or (self.equity_start > 0 and equity_now <= floor):
            self.loss_hit = True
            return f"night loss limit {self.loss_pct}% hit"
        if self.entries >= self.max_entries:
            return f"max {self.max_entries} entries tonight"
        if self.paused_until and now < self.paused_until:
            return f"{self.streak_n} losses in a row: paused until {to_local(self.paused_until, self.tz):%H:%M}"
        return None

    def coin_block(self, coin: str, open_coins: list[str]) -> str | None:
        if len(open_coins) >= self.max_open:
            return f"max {self.max_open} open"
        if self.per_coin[coin] >= self.max_same_coin:
            return f"max {self.max_same_coin} entries on {coin}"
        return None

    def on_entry(self, coin: str) -> None:
        self.entries += 1
        self.per_coin[coin] += 1

    def on_close(self, pnl_usd: float, now: datetime) -> str | None:
        """Record a closed trade. Returns a message when the streak pause starts."""
        if pnl_usd >= 0:
            self.streak = 0
            return None
        self.streak += 1
        if self.streak < self.streak_n:
            return None
        self.streak, self.streak_cut = 0, True
        self.paused_until = now + self.streak_pause
        return (f"{self.streak_n} losses in a row: pause {int(self.streak_pause.total_seconds() // 60)} min, "
                f"then size x{self.streak_mult} for the rest of the night")

    @property
    def size_mult(self) -> float:
        return self.streak_mult if self.streak_cut else 1.0
