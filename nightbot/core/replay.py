"""Replay a past night from the db only: the same agents, Chief and rules, fed what was stored up to each moment.

What the db keeps, and so what a replay can see:
  candles       full history (1m 30 days, 5m 180 days)  -> 04 Chart, regime, Debate's BTC check, 09 Risk's ATR
  whales        from the day the tape started            -> 03 Whale (empty before that: "0 buys")
  book          summary rows only (best bid/ask, depth within 1%) -> 05 Flow on a 1-level book per side
  posts         announcements                            -> 07 Sentiment
Nothing after the moment is ever read: every input is cut at t. A replay is never called a result.
"""

from __future__ import annotations

import bisect
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from agents.base import Agent, Ctx, Vote, safe_run
from agents.chart import Bar, ChartRules, chart_data, history
from agents.flow import BookWatch, FlowRules
from agents.risk import Account
from agents.sentiment import Announcements, price_flat
from agents.whales import WhaleEvent, load_events
from core import db
from core.loop import Decision, RegimeReading
from core.night import Calendar


def cut(bars: Mapping[str, Sequence[Bar]], t: datetime) -> dict[str, list[Bar]]:
    """Only candles that started before t (the agents themselves use only the closed ones)."""
    out = {}
    for tf, rows in bars.items():
        k = bisect.bisect_left([b.ts for b in rows], t)
        out[tf] = list(rows[:k])
    return out


@dataclass
class HistoricDesk:
    """Builds ctx.data for (coin, t) from the db, the way the live desk would have had it."""

    con: sqlite3.Connection
    cal: Calendar
    chart_rules: ChartRules
    flow_rules: FlowRules
    news: Announcements
    fee_pct: float
    order_style: str
    equity: float
    whale_max_age: timedelta
    fb_window: timedelta
    span: tuple[datetime, datetime]
    bars: dict[str, dict[str, list[Bar]]] = field(default_factory=dict)
    whales: dict[str, list[WhaleEvent]] = field(default_factory=dict)
    books: dict[str, list[tuple[datetime, float, float, float, float]]] = field(default_factory=dict)
    account: Callable[[datetime], Account] | None = None       # the paper desk's own account (step 18)

    def load(self, coin: str) -> None:
        start, end = self.span
        if coin not in self.bars:
            self.bars[coin] = chart_data(self.con, coin, end, start, self.chart_rules)   # start = night start
            self.whales[coin] = [e for e in load_events(self.con, coin, start - self.whale_max_age) if e.ts <= end]
            rows = self.con.execute("SELECT ts, bid, ask, depth_bid, depth_ask FROM book WHERE coin=? AND ts>=? "
                                    "AND ts<=? ORDER BY ts", (coin, db.iso(start - timedelta(minutes=1)),
                                                              db.iso(end))).fetchall()
            self.books[coin] = [(datetime.fromisoformat(ts), b, a, db_, da) for ts, b, a, db_, da in rows]

    def book_view(self, coin: str, t: datetime) -> dict[str, Any] | None:
        """The last summary row within a minute before t, as a 1-level book per side."""
        rows = self.books.get(coin, [])
        k = bisect.bisect_right([r[0] for r in rows], t) - 1
        if k < 0 or t - rows[k][0] > timedelta(minutes=1):
            return None
        _, bid, ask, dbid, dask = rows[k]
        if not bid or not ask:
            return None
        bw = BookWatch(self.flow_rules)
        book = {"bids": [[bid, dbid / bid]], "asks": [[ask, dask / ask]]}
        bw.on_book(coin, book, t - timedelta(seconds=self.flow_rules.wall_age.total_seconds() + 1))
        bw.on_book(coin, book, t)
        return bw.view(coin, t)

    def ctx_data(self, coin: str, t: datetime) -> dict[str, Any]:
        self.load(coin)
        self.load("BTC")
        bars = cut(self.bars[coin], t)
        breaks = history(coin, bars, t, self.chart_rules)[0] if bars.get("15m") else []
        m1 = bars.get("1m_night") or []
        return {"whales": [e for e in self.whales[coin] if t - self.whale_max_age <= e.ts <= t],
                "price": m1[-1].c if m1 else None, "bars": bars, "btc_bars": cut(self.bars["BTC"], t),
                "flow": self.book_view(coin, t), "fee_pct": self.fee_pct, "order_style": self.order_style,
                "flow_profile": None, "size_usd": None,
                "sentiment": self.news.view(coin, t, price_flat(bars, t, self.news.rules)),
                "false_breaks": [b.decided for b in breaks if b.outcome == "failed" and b.decided
                                 and timedelta(0) <= t - b.decided <= self.fb_window],
                "account": self.account(t) if self.account else Account(self.equity, equity_night_start=self.equity),
                "corr": {},
                "session_mult": self.cal.size_mult(t), "session": self.cal.session(t).name}


def run_tick(desk: HistoricDesk, *, agents: Sequence[Agent], judges: Sequence[Agent], chief: Any, coin: str,
             t: datetime, regime: RegimeReading) -> Decision:
    """What the loop does for one coin at one tick: 03-07, then 08 and 09 with the votes, then the Chief."""
    data = {**desk.ctx_data(coin, t), "regime": regime.state}
    votes: list[Vote] = [safe_run(a, Ctx(coin, t, data)) for a in agents]
    for j in judges:
        votes.append(safe_run(j, Ctx(coin, t, {**data, "votes": tuple(votes)})))
    d: Decision = chief.decide(coin, votes, regime, t)
    return d
