"""Step 15 proof: real historical breakouts run through the exit ladder on real 1m candles. A REPLAY, not a result:
the entry is forced at the breakout (the desk's own vetoes are not asked) so the exits can be shown step by step."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from agents.chart import Bar, Break, load_bars
from core.clock import to_local
from core.indicators import atr
from manage.exits import ExitRules, Pos, chat, new_position, step


@dataclass(frozen=True)
class Replayed:
    brk: Break
    pos: Pos
    lines: tuple[str, ...]


def entry_atr(con: sqlite3.Connection, coin: str, at: datetime, n: int) -> float:
    """15m ATR from candles that closed before the entry (nothing from later)."""
    bars = [b for b in load_bars(con, coin, "15m", at - timedelta(days=2), at) if b.ts + timedelta(minutes=15) <= at]
    return atr([b.h for b in bars], [b.l for b in bars], [b.c for b in bars], n)[-1] if len(bars) > n else 0.0


def replay_trade(con: sqlite3.Connection, brk: Break, r: ExitRules, *, usd: float, maker_pct: float,
                 taker_pct: float, atr_n: int, until: datetime, tz: str) -> Replayed | None:
    """Enter at the open of the first 1m candle after the breakout was decided; run every closed 1m candle through
    the ladder until the position is gone or `until`."""
    at = brk.decided
    if at is None:
        return None
    bars = load_bars(con, brk.coin, "1m", at, until)
    a = entry_atr(con, brk.coin, at, atr_n)
    if not bars or a <= 0:
        return None
    entry = bars[0].o
    qty = usd / entry
    p = new_position(brk.coin, entry=entry, qty=qty, atr=a, opened=bars[0].ts, entry_fee=usd * maker_pct / 100,
                     fee_pct=taker_pct, r=r)
    lines = [f"{to_local(bars[0].ts, tz):%H:%M} ENTRY {brk.coin} @{entry:.6g} qty {qty:,.6g} ATR15 {a:.6g} "
             f"stop {p.stop:.6g} "
             f"TP1 {p.level(r.tp1_atr):.6g} TP2 {p.level(r.tp2_atr):.6g} (fee in ${p.entry_fee:,.2f})"]
    for bar in bars:
        before = p
        p = step(p, bar, bar.ts + timedelta(minutes=1), r)
        lines += [f"{to_local(f.ts, tz):%H:%M} " + chat(p, f, before.stop) for f in p.fills[len(before.fills):]]
        if p.stop != before.stop and p.open:
            lines.append(f"{to_local(bar.ts + timedelta(minutes=1), tz):%H:%M} stop {before.stop:.6g} -> {p.stop:.6g}")
        if not p.open:
            break
    if p.open:
        lines.append(f"still open at {to_local(until, tz):%H:%M}: {p.qty:,.6g} left")
    return Replayed(brk, p, tuple(lines))


def first_bar(con: sqlite3.Connection, coin: str, at: datetime) -> Bar | None:
    got = load_bars(con, coin, "1m", at, at + timedelta(minutes=5))
    return got[0] if got else None
