"""Breakouts found in stored candles, graded as the Chart Reader saw them at the time (step 7 proof, review)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta

from agents.chart import Bar, ChartRules, Graded, chart_data, closed, grade, history, load_bars, magnet, vwap
from core.night import Calendar
from web.chart_card import Card


def graded_breaks(con: sqlite3.Connection, coin: str, cal: Calendar, r: ChartRules, *, since: datetime,
                  now: datetime) -> list[Graded]:
    """Every breakout of `coin` whose candle started at or after `since`, graded at the moment it was decided
    (or now, if still pending). VWAP and magnet are taken as of that moment, never from later candles."""
    bars = chart_data(con, coin, now, cal.last_start(now), r)
    breaks, s5, _, s1h = history(coin, bars, now, r)
    out = []
    for i, b in enumerate(breaks):
        if b.ts < since:
            continue
        t = b.decided or now
        night = load_bars(con, coin, "1m", cal.last_start(t), t)
        day5 = [x for x in s5.bars if t - timedelta(hours=r.profile_h) <= x.ts and x.ts + timedelta(minutes=5) <= t]
        out.append(grade(b, breaks[:i], s1h, r, vw=vwap(closed(night, "1m", t)), mag=magnet(day5, r.profile_bins)))
    return out


def card_for(g: Graded, bars15: Sequence[Bar], r: ChartRules, *, before: int, after: int) -> Card:
    """Chart card around one breakout: `before` 15m candles ahead of it, `after` behind it."""
    i = next((k for k, b in enumerate(bars15) if b.ts == g.brk.ts), len(bars15) - 1)
    window = bars15[max(0, i - before):i + after + 1]
    lv = g.levels
    mag = lv.get("magnet")
    lo, hi = min(b.l for b in window), max(b.h for b in window)
    half = (hi - lo) / r.profile_bins
    return Card(title=f"{g.brk.coin}  grade {g.grade}  ({g.brk.outcome})", subtitle=g.line(), bars=window,
                resistance=g.brk.level, vwap=lv.get("vwap"),
                magnet=(mag - half, mag + half) if isinstance(mag, float) else None, marked=g.brk.ts)
