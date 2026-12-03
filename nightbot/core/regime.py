"""Agent 02 Regime (page 5): what kind of night is it? TREND, CHOP or RISK-OFF, read from BTC.

Slow and careful: it only labels. A change of state needs N readings in a row; RISK-OFF wins every tie;
missing data reads as RISK-OFF. Every other rule asks Regime first, and Regime has a veto.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import structlog

from core import db
from core.config import Config
from core.indicators import atr, ema, pct
from core.loop import RegimeReading

log = structlog.get_logger(agent="02 Regime")
TREND, CHOP, RISK_OFF = "TREND", "CHOP", "RISK-OFF"


@dataclass(frozen=True)
class RegimeRules:
    ema_bars: int
    chop_pct: float
    chop_h: float
    drop_pct: float
    drop_h: float
    atr_mult: float
    atr_n: int
    atr_normal: int
    confirm: int

    @classmethod
    def from_config(cls, cfg: Config) -> RegimeRules:
        g = cfg.get
        return cls(ema_bars=g("regime.btc_ema_bars_1h"), chop_pct=g("regime.chop_range_pct"),
                   chop_h=g("regime.chop_hours"), drop_pct=g("regime.riskoff_drop_pct_4h"),
                   drop_h=g("regime.drop_window_h"), atr_mult=g("regime.riskoff_atr_mult"),
                   atr_n=g("regime.atr_period"), atr_normal=g("regime.atr_normal_bars"),
                   confirm=g("regime.confirm_readings"))


def raw_state(r: RegimeRules, c1h: Sequence[Sequence[float]], c1m: Sequence[Sequence[float]]
              ) -> tuple[str, list[str], dict[str, float]]:
    """One reading from closed BTC candles. Rows are (o, h, l, c). Returns state, reasons, metrics."""
    need_1h, need_1m = r.atr_normal + r.atr_n + 1, int(max(r.chop_h, r.drop_h) * 60)
    if len(c1h) < max(need_1h, r.ema_bars + 1) or len(c1m) < need_1m:
        return RISK_OFF, [f"not enough BTC history ({len(c1h)} 1h, {len(c1m)} 1m)"], {}
    closes = [x[3] for x in c1h]
    e = ema(closes, r.ema_bars)
    a = atr([x[1] for x in c1h], [x[2] for x in c1h], closes, r.atr_n)
    normal = sum(a[-r.atr_normal - 1:-1]) / r.atr_normal
    window = c1m[-int(r.chop_h * 60):]
    hi, lo = max(x[1] for x in window), min(x[2] for x in window)
    m = {"chg_4h": pct(c1m[-1][3], c1m[-int(r.drop_h * 60)][3]), "atr_x": a[-1] / normal,
         "ema": e[-1], "close": closes[-1], "range_6h": pct(hi, lo)}
    facts = f"BTC {m['chg_4h']:+.1f}% {r.drop_h:g}h, ATR {m['atr_x']:.1f}x"
    if m["chg_4h"] < -r.drop_pct or m["atr_x"] > r.atr_mult:   # checked first: RISK-OFF wins every tie
        return RISK_OFF, [facts, "drop" if m["chg_4h"] < -r.drop_pct else "ATR spike"], m
    if m["range_6h"] <= r.chop_pct:
        return CHOP, [facts, f"range {m['range_6h']:.1f}% for {r.chop_h:g}h"], m
    if closes[-1] > e[-1] and e[-1] > e[-2]:
        return TREND, [facts, f"above rising {r.ema_bars}-bar 1h EMA"], m
    return CHOP, [facts, f"no trend: {'below' if closes[-1] <= e[-1] else 'flat/falling'} {r.ema_bars}-bar EMA"], m


@dataclass
class Regime:
    """Holds the confirmed state. update() applies the N-readings rule."""

    rules: RegimeRules
    coin: str = "BTC"
    state: str = RISK_OFF
    pending: str | None = None
    pending_n: int = 0
    changed_at: datetime | None = None
    reasons: tuple[str, ...] = ("starting: RISK-OFF until readings agree",)
    history: list[tuple[datetime, str]] = field(default_factory=list)

    def update(self, raw: str, reasons: Sequence[str], now: datetime) -> RegimeReading:
        self.history.append((now, raw))
        if raw == self.state:
            self.pending, self.pending_n = None, 0
            n = self.rules.confirm
        else:
            self.pending_n = self.pending_n + 1 if raw == self.pending else 1
            self.pending = raw
            n = self.pending_n
            if n >= self.rules.confirm:
                self.state, self.pending, self.pending_n, self.changed_at = raw, None, 0, now
                log.info("regime changed", state=raw, at=db.iso(now))
        self.reasons = (f"{self.state} ({min(n, self.rules.confirm)}/{self.rules.confirm})"
                        + (f", reading {raw} {n}/{self.rules.confirm}" if raw != self.state else ""), *reasons)
        return RegimeReading(self.state, self.reasons)

    def read(self, con: sqlite3.Connection, now: datetime) -> RegimeReading:
        c1h, c1m = load_btc(con, self.coin, now, self.rules)
        raw, reasons, _ = raw_state(self.rules, c1h, c1m)
        reading = self.update(raw, reasons, now)
        log.info(f"02 Regime   {reading.reasons[0]} {reasons[0]}")
        return reading

    def reading(self, con: sqlite3.Connection, now: datetime, every: timedelta) -> RegimeReading:
        """What the loop calls: a normal reading, or a warm start after a long pause (e.g. the day)."""
        if not self.history or now - self.history[-1][0] > 2 * every:
            return self.warm_start(con, now, every)
        return self.read(con, now)

    def warm_start(self, con: sqlite3.Connection, now: datetime, every: timedelta) -> RegimeReading:
        """Apply the same rule to the readings history would have given, so a restart isn't blind."""
        for k in range(self.rules.confirm - 1, 0, -1):
            raw, reasons, _ = raw_state(self.rules, *load_btc(con, self.coin, now - k * every, self.rules))
            self.update(raw, reasons, now - k * every)
        return self.read(con, now)


def load_btc(con: sqlite3.Connection, coin: str, now: datetime, r: RegimeRules
             ) -> tuple[list[Any], list[Any]]:
    """Closed candles only: 1h buckets that ended by now, 1m minutes that ended by now."""
    hour_cut = db.iso(now - timedelta(hours=1))
    minute_cut = db.iso(now - timedelta(minutes=1))
    n1h = r.atr_normal + r.atr_n + r.ema_bars + 2
    n1m = int(max(r.chop_h, r.drop_h) * 60) + 1
    c1h = con.execute("SELECT o,h,l,c FROM candles WHERE coin=? AND tf='1h' AND ts<=? ORDER BY ts DESC LIMIT ?",
                      (coin, hour_cut, n1h)).fetchall()[::-1]
    c1m = con.execute("SELECT o,h,l,c FROM candles WHERE coin=? AND tf='1m' AND ts<=? ORDER BY ts DESC LIMIT ?",
                      (coin, minute_cut, n1m)).fetchall()[::-1]
    return c1h, c1m
