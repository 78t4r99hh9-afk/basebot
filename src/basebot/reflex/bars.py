"""Fixed-timeframe OHLCV bars, gap filling, and a live bar builder."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from basebot.constants import SECONDS_PER_MINUTE


@dataclass(frozen=True, slots=True)
class Bar:
    ts: int  # bar open time, unix seconds, aligned to the timeframe
    open: float
    high: float
    low: float
    close: float
    volume_usd: float

    def valid(self) -> bool:
        prices = (self.open, self.high, self.low, self.close)
        return (
            all(p > 0 for p in prices)
            and self.high >= max(self.open, self.close)
            and self.low <= min(self.open, self.close)
            and self.volume_usd >= 0
        )


def step_seconds(timeframe_minutes: int) -> int:
    return timeframe_minutes * SECONDS_PER_MINUTE


def align(ts: int, step: int) -> int:
    return ts - ts % step


def normalize(bars: Iterable[Bar], step: int) -> list[Bar]:
    """Sort, drop invalid/duplicate/misaligned bars, and fill gaps with flat
    zero-volume bars at the previous close (no trades in that interval)."""
    clean = sorted(
        {b.ts: b for b in bars if b.valid() and b.ts % step == 0}.values(), key=lambda b: b.ts
    )
    out: list[Bar] = []
    for b in clean:
        if out:
            prev = out[-1]
            t = prev.ts + step
            while t < b.ts:
                c = prev.close
                out.append(Bar(t, c, c, c, c, 0.0))
                t += step
        out.append(b)
    return out


@dataclass
class _Forming:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume_usd: float

    def bar(self) -> Bar:
        return Bar(self.ts, self.open, self.high, self.low, self.close, self.volume_usd)


@dataclass
class BarBuilder:
    """Builds bars from live price samples (e.g. each snapshot). Volume per bar is
    the largest rolling 5-minute volume seen during the bar."""

    step: int
    bars: list[Bar] = field(default_factory=list)
    _cur: _Forming | None = None

    def seed(self, history: Sequence[Bar]) -> None:
        self.bars = normalize(history, self.step)

    def add(self, ts: int, price: float, volume_window_usd: float | None) -> Bar | None:
        """Feed one sample. Returns the bar that just closed, if any."""
        if price <= 0:
            return None
        t = align(ts, self.step)
        closed: Bar | None = None
        if self._cur is not None and t > self._cur.ts:
            closed = self._cur.bar()
            self.bars = normalize([*self.bars, closed], self.step)
            self._cur = None
        if self.bars and t <= self.bars[-1].ts:
            return closed  # sample belongs to an already-closed bar; ignore
        if self._cur is None:
            o = self.bars[-1].close if self.bars else price
            self._cur = _Forming(t, o, max(o, price), min(o, price), price, 0.0)
        else:
            c = self._cur
            c.high, c.low, c.close = max(c.high, price), min(c.low, price), price
        if volume_window_usd is not None:
            self._cur.volume_usd = max(self._cur.volume_usd, volume_window_usd)
        return closed

    def last_price(self) -> float | None:
        if self._cur is not None:
            return self._cur.close
        return self.bars[-1].close if self.bars else None
