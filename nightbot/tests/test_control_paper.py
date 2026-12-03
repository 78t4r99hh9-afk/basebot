"""Page 17 owner commands (what they do to the desk) and the page 18 paper desk's honest candle fills."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from agents.base import Vote
from agents.chart import Bar
from agents.risk import DeskState
from conftest import T0
from core import db
from core.config import Config
from core.control import DeskControl
from core.loop import Decision
from core.paper import PaperDesk, force_close
from core.pnl import pnl
from manage.exits import ExitRules, HoldOver

NIGHT = "2026-11-30"


@dataclass
class FakeExec:
    skips: dict[str, datetime] = field(default_factory=dict)
    resumed: int = 0

    def resume(self) -> None:
        self.resumed += 1


def control(cfg: Config, tmp_path: Path) -> tuple[DeskControl, FakeExec, sqlite3.Connection]:
    con = db.connect(":memory:")
    ex = FakeExec()

    async def fire(why: str, now: datetime) -> dict[str, Any]:
        return {"closed": ["XYZ"], "why": why}

    c = DeskControl(con, DeskState(tmp_path / "desk_state.json"), ex, HoldOver(), ExitRules.from_config(cfg), fire,
                    lambda: 10_000.0, lambda: "CHOP", lambda: NIGHT, lambda t: t + timedelta(hours=8))
    return c, ex, con


def test_owner_commands(cfg: Config, tmp_path: Path) -> None:
    c, ex, con = control(cfg, tmp_path)
    con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, night, pnl_usd, closed) VALUES "
                "('a', 'ABC', 1.0, 10, 0.9, ?, ?, -2.5, ?)", (db.iso(T0), NIGHT, db.iso(T0)))
    con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, night) VALUES "
                "('b', 'XYZ', 2.0, 5, 1.9, ?, ?)", (db.iso(T0), NIGHT))
    s = c.status()
    assert "equity $10,000.00" in s and "-$2.50" in s and "XYZ 5 @2 stop 1.9" in s and "PAUSED" not in s
    assert c.why("XYZ") == "no decision on XYZ yet"
    con.execute("INSERT INTO decisions (night, ts, coin, action, wscore, why, votes) VALUES (?,?,?,?,?,?,?)",
                (NIGHT, db.iso(T0), "XYZ", "SKIP", 0.41, "Risk veto", '{"09 Risk": 0.0, "02 Chart": 0.8}'))
    assert "SKIP XYZ 0.41 | Risk veto | votes 02:0.80 09:0.00" in c.why("XYZ")
    assert "PAUSED" in c.pause(T0) and "PAUSED (owner /pause)" in c.status()
    assert "resumed" in c.resume() and ex.resumed == 1 and "PAUSED" not in c.status()
    assert asyncio.run(c.flat(T0)) == "FLAT: closed XYZ; PAUSED until /resume."
    assert "skipped until" in c.skip("ABC", T0) and ex.skips["ABC"] == T0 + timedelta(hours=8)
    assert "held over" in c.hold("XYZ")
    assert c.hold("ABC").startswith("refused")


def bars(prices: Sequence[tuple[float, float, float, float]]) -> list[Bar]:
    return [Bar(T0 + timedelta(minutes=i), o, h, lo, cl, 1.0) for i, (o, h, lo, cl) in enumerate(prices)]


def paper(cfg: Config, series: list[Bar]) -> PaperDesk:
    j = db.connect(":memory:")
    d = PaperDesk(j, j, ExitRules.from_config(cfg), NIGHT, 10_000.0, 0.6, 1.2, 1.2, T0 + timedelta(hours=2))
    d.bars["XYZ"] = series
    return d


def decision(stop: float) -> Decision:
    risk = Vote("09 Risk", "XYZ", "buy", 1.0, False, ("ok",), 0.0, levels={"stop": stop, "risk_usd": 10.0})
    return Decision("XYZ", "BUY", 0.9, 1000.0, "A-break", (risk,))


def test_paper_entry_fills_only_when_a_candle_trades_below_the_limit(cfg: Config) -> None:
    flat = bars([(100, 100.1, 100.0, 100.0)] * 5)
    d = paper(cfg, flat)
    assert d.enter(decision(98.8), T0 + timedelta(minutes=2)) is False          # low == limit: no fill
    d = paper(cfg, bars([(100, 100.1, 100.0, 100.0)] * 2 + [(100, 100.1, 99.9, 100.0)] * 3))
    assert d.enter(decision(98.8), T0 + timedelta(minutes=2)) is True
    assert d.enter(decision(98.8), T0 + timedelta(minutes=3)) is False          # already open
    (row,) = d.jcon.execute("SELECT side, qty, px, fee_usd FROM orders").fetchall()
    assert row[0] == "buy" and abs(row[1] * row[2] - 1000) < 1e-6 and abs(row[3] - 6.0) < 1e-6
    acct = d.account(T0 + timedelta(minutes=4))
    assert acct.cash_usd < 10_000 and acct.positions[0].coin == "XYZ"


def test_paper_stop_closes_and_pnl_matches_the_one_formula(cfg: Config) -> None:
    series = bars([(100, 100.1, 100.0, 100.0)] * 2 + [(100, 100.1, 99.9, 100.0), (100, 100, 98, 98.2),
                                                       (98, 98.5, 97.5, 98.0)])
    d = paper(cfg, series)
    assert d.enter(decision(98.8), T0 + timedelta(minutes=2))
    d.step_to(T0 + timedelta(minutes=5))
    assert not d.open and len(d.results) == 1
    buys = d.jcon.execute("SELECT qty, px FROM orders WHERE side='buy'").fetchall()
    sells = d.jcon.execute("SELECT qty, px FROM orders WHERE side='sell'").fetchall()
    fees = d.jcon.execute("SELECT SUM(fee_usd) FROM orders").fetchone()[0]
    assert abs(pnl(buys, sells, fees) - d.results[0]) < 1e-6 and d.results[0] < 0
    (why, closed) = d.jcon.execute("SELECT exit_why, closed FROM positions").fetchone()
    assert why and closed
    assert d.jcon.execute("SELECT COUNT(*) FROM journal WHERE kind='exit_record'").fetchone()[0] == 1


def test_force_close_at_end_of_data(cfg: Config) -> None:
    d = paper(cfg, bars([(100, 100.1, 100.0, 100.0)] * 2 + [(100, 100.1, 99.9, 100.0)] * 3))
    assert d.enter(decision(98.8), T0 + timedelta(minutes=2))
    force_close(d, T0 + timedelta(minutes=5), "end of data")
    assert not d.open and d.jcon.execute("SELECT exit_why FROM positions").fetchone()[0] == "end of data"
