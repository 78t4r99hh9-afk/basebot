"""The paper desk for replays (page 18): same agents, same Chief, same exit ladder; only the clock and the broker
differ. Fills are honest and from candles only:

  entry  post-only limit at the last 1m close (the bid, roughly); it fills only if a later 1m candle within
         execution.entry_tif_s (rounded up to one candle) trades BELOW it; maker fee. Otherwise: skipped.
  exits  manage.exits.step on every closed 1m candle (stop first, gaps fill worse); taker fee.
Every order and position goes into the same tables as a live night, so the journal, the morning report and the
replay report all read PnL through core.pnl.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from agents.chart import Bar, load_bars
from agents.risk import Account, OpenPos
from core import db
from core.loop import Decision
from manage.exits import ExitRules, Pos, new_position, record, step


@dataclass
class PaperDesk:
    jcon: sqlite3.Connection                   # where this replay's rows go
    data: sqlite3.Connection                   # candles
    rules: ExitRules
    night: str
    equity0: float
    maker_pct: float
    taker_pct: float
    stop_atr: float
    until: datetime                            # bars are loaded up to here (after the 06:50 close)
    bars: dict[str, list[Bar]] = field(default_factory=dict)
    open: dict[str, tuple[str, Pos]] = field(default_factory=dict)
    seen: dict[str, datetime] = field(default_factory=dict)
    cash: float = 0.0
    results: list[float] = field(default_factory=list)
    n: int = 0
    tags: dict[str, str] = field(default_factory=dict)          # pid -> setup grade text

    def __post_init__(self) -> None:
        self.cash = self.equity0

    def m1(self, coin: str) -> list[Bar]:
        if coin not in self.bars:
            start = self.until - timedelta(hours=12)
            self.bars[coin] = load_bars(self.data, coin, "1m", start, self.until)
        return self.bars[coin]

    def price(self, coin: str, t: datetime) -> float | None:
        got = [b for b in self.m1(coin) if b.ts + timedelta(minutes=1) <= t]
        return got[-1].c if got else None

    def account(self, t: datetime) -> Account:
        pos = tuple(OpenPos(p.coin, p.qty, p.entry, p.stop, p.qty * p.stop * self.taker_pct / 100)
                    for _, p in self.open.values())
        prices = {c: px for c in self.open if (px := self.price(c, t)) is not None}
        return Account(self.cash, pos, prices, equity_night_start=self.equity0, results=tuple(self.results))

    def enter(self, d: Decision, t: datetime) -> bool:
        if d.coin in self.open or d.size_usd <= 0:
            return False
        risk = next((v.levels for v in d.votes if v.agent.startswith("09")), None)
        limit = self.price(d.coin, t)
        if not risk or limit is None:
            return False
        nxt = [b for b in self.m1(d.coin) if t <= b.ts < t + timedelta(minutes=1)]
        if not nxt or nxt[0].l >= limit:                           # nothing traded through the bid: no fill
            return False
        qty = d.size_usd / limit
        stop = float(risk["stop"])
        fee = qty * limit * self.maker_pct / 100
        self.n += 1
        oid = f"n{self.night.replace('-', '')[-4:]}-{d.coin}-e0-{self.n}"
        pid = f"{self.night}-{d.coin}-{oid}"
        fill = nxt[0].ts + timedelta(minutes=1)
        self.order(oid, fill, coin=d.coin, side="buy", qty=qty, px=limit, fee=fee, why="entry")
        planned = float(risk.get("qty") or qty)
        self.jcon.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, fees_usd, night, atr, risk_usd) "
                          "VALUES (?,?,?,?,?,?,?,?,?,?)", (pid, d.coin, limit, qty, stop, db.iso(fill), fee,
                                                           self.night, (limit - stop) / self.stop_atr,
                                                           float(risk.get("risk_usd") or 0) * qty / planned))
        p = new_position(d.coin, entry=limit, qty=qty, atr=(limit - stop) / self.stop_atr, opened=fill,
                         entry_fee=fee, fee_pct=self.taker_pct, r=self.rules, stop=stop)
        self.open[d.coin], self.seen[d.coin] = (pid, p), fill
        self.cash -= qty * limit + fee
        self.tags[pid] = d.why
        return True

    def order(self, oid: str, t: datetime, *, coin: str, side: str, qty: float, px: float, fee: float,
              why: str) -> None:
        self.jcon.execute("INSERT INTO orders (id, ts, coin, side, qty, px, status, mode, kind, filled, avg_px, "
                          "fee_usd, slip_pct, why) VALUES (?,?,?,?,?,?,'filled','REPLAY','limit',?,?,?,0,?)",
                          (oid, db.iso(t), coin, side, qty, px, qty, px, fee, why))

    def step_to(self, t: datetime) -> None:
        """Every closed 1m candle up to t through the exit ladder."""
        for coin in list(self.open):
            pid, p = self.open[coin]
            before = len(p.fills)
            for b in self.m1(coin):
                if b.ts < self.seen[coin] or b.ts + timedelta(minutes=1) > t:
                    continue
                p = step(p, b, b.ts + timedelta(minutes=1), self.rules)
                self.seen[coin] = b.ts + timedelta(minutes=1)
                if not p.open:
                    break
            for f in p.fills[before:]:
                self.n += 1
                self.sold(coin, f)
            self.open[coin] = (pid, p)
            if not p.open:
                self.close(pid, p)
                del self.open[coin]

    def sold(self, coin: str, f: Any) -> None:
        self.n += 1
        self.order(f"n{self.night.replace('-', '')[-4:]}-{coin}-{f.step.replace(' ', '')}-{self.n}", f.ts, coin=coin,
                   side="sell", qty=f.qty, px=f.px, fee=f.fee_usd, why=f"exit {f.step}")
        self.cash += f.qty * f.px - f.fee_usd

    def close(self, pid: str, p: Pos) -> None:
        last = p.fills[-1]
        self.jcon.execute("UPDATE positions SET qty=0, closed=?, exit_px=?, exit_why=?, pnl_usd=? WHERE id=?",
                          (db.iso(last.ts), last.px, last.step, round(p.pnl_usd, 2), pid))
        self.jcon.execute("INSERT INTO journal VALUES (?,?,?,?)", (self.night, db.iso(last.ts), "exit_record",
                                                                    json.dumps(record_dict(p))))
        self.results.append(p.pnl_usd)


def record_dict(p: Pos) -> dict[str, Any]:
    from dataclasses import asdict  # noqa: PLC0415
    return asdict(record(p))


def force_close(desk: PaperDesk, t: datetime, why: str) -> None:
    """End of data: anything still open is closed at the last price (should not happen after 06:50)."""
    from manage.exits import sell  # noqa: PLC0415

    for coin in list(desk.open):
        pid, p = desk.open.pop(coin)
        p = sell(replace(p, carry=0.0), why, p.qty, desk.price(coin, t) or p.entry, t)
        desk.sold(coin, p.fills[-1])
        desk.close(pid, p)
