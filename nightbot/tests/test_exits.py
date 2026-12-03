"""Page 15 exits: a fixture path hits TP1, TP2 and the trail and its PnL matches a hand count to the cent; stops
only move up; the 06:50 close happens on a fake clock."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from agents.chart import Bar
from conftest import T0
from core.config import Config
from manage.exits import ExitRules, HoldOver, chat, clock_rules, new_position, record, sell, signals, step

START = T0 + timedelta(minutes=30)                 # 23:30 Los Angeles


def rules(cfg: Config) -> ExitRules:
    return ExitRules.from_config(cfg)


def pos(cfg: Config, **kw: Any) -> Any:
    return new_position("XYZ", entry=100.0, qty=10.0, atr=2.0, opened=START, entry_fee=1.0, fee_pct=0.1,
                        r=rules(cfg), **kw)


def run(cfg: Config, p: Any, bars: Sequence[tuple[float, float, float, float]], start: datetime = START) -> Any:
    for i, (o, h, lo, c) in enumerate(bars):
        t = start + timedelta(minutes=i + 1)
        p = step(p, Bar(t - timedelta(minutes=1), o, h, lo, c, 1), t, rules(cfg))
    return p


PATH = [(100, 101, 99.5, 100.8), (100.8, 102.3, 100.5, 102.1), (102.1, 104.5, 101.8, 104.2),
        (104.2, 106, 104, 105.9), (105, 105.2, 102.5, 103)]


def test_fixture_path_hits_tp1_tp2_and_trail_pnl_to_the_cent(cfg: Config) -> None:
    p = run(cfg, pos(cfg), PATH)
    steps = [(f.step, f.qty, f.px) for f in p.fills]
    assert steps == [("TP1", 4.0, 102.0), ("TP2", 3.0, 104.0), ("trail", 3.0, 102.9)]
    hand = (4 * 102 + 3 * 104 + 3 * 102.9) - 1000 - 1.00 - (0.408 + 0.312 + 0.3087)
    assert round(p.pnl_usd, 2) == round(hand, 2) == 26.67
    assert round(p.r, 2) == round(hand / (24 + 1 + 0.976), 2) == 1.03
    rec = record(p)
    assert rec.exits == "TP1 102, TP2 104, trail 102.9" and rec.reason == "trail" and rec.held == "0 h 5 min"
    assert rec.fees == 2.03


def test_tp1_moves_the_stop_to_entry_plus_fees_and_the_chat_line(cfg: Config) -> None:
    p0 = pos(cfg)
    p = run(cfg, p0, PATH[:2])
    assert p.stop == pytest.approx(100.0 + 0.1 + 0.1)
    line = chat(p, p.fills[0], p0.stop)
    assert line == "EXIT XYZ TP1 40% @102 +$7.59, stop -> entry"
    done = run(cfg, pos(cfg), PATH)
    assert chat(done, done.fills[-1], 0).endswith("total +$26.67 (+1.03R)")


def test_stops_only_move_up(cfg: Config) -> None:
    rng = random.Random(15)
    for _ in range(300):
        px, bars = 100.0, []
        for _ in range(200):
            o = px
            px *= 1 + rng.gauss(0, 0.006)
            bars.append((o, max(o, px) * 1.002, min(o, px) * 0.998, px))
        p = run(cfg, pos(cfg), bars)
        stops = p.stops
        assert all(b > a for a, b in zip(stops, stops[1:], strict=False))
        assert sum(f.qty for f in p.fills) + p.qty == pytest.approx(10.0)


def test_stop_first_and_gap_fills_worse(cfg: Config) -> None:
    p = run(cfg, pos(cfg), [(100, 102.5, 97.0, 98)])                       # both in one candle: the stop counts
    assert [(f.step, f.px) for f in p.fills] == [("stop", 97.6)]
    gap = run(cfg, pos(cfg), [(96.0, 96.5, 95.0, 95.5)])
    assert gap.fills[0].px == 96.0 and gap.pnl_usd < -24


def test_time_stop_half_at_90_then_all_at_150(cfg: Config) -> None:
    flat = [(100, 100.5, 99.5, 100)] * 150
    p = run(cfg, pos(cfg), flat[:89])
    assert p.fills == ()
    p = run(cfg, pos(cfg), flat[:90])
    assert [(f.step, f.qty) for f in p.fills] == [("time", 5.0)]
    p = run(cfg, pos(cfg), flat)
    assert [(f.step, f.qty) for f in p.fills] == [("time", 5.0), ("time", 5.0)] and not p.open


def test_0650_close_on_a_fake_clock_unless_hold_over(cfg: Config) -> None:
    late = T0 + timedelta(hours=7, minutes=48)                              # 06:48 Los Angeles
    p = replace(pos(cfg), opened=late, tp1=True)
    assert clock_rules(p, 101.0, late + timedelta(minutes=1), rules(cfg)).fills == ()
    closed = clock_rules(p, 101.0, late + timedelta(minutes=2), rules(cfg))
    assert [(f.step, f.qty, f.px) for f in closed.fills] == [("06:50", 10.0, 101.0)]
    held = clock_rules(replace(p, hold_over=True), 101.0, late + timedelta(minutes=2), rules(cfg))
    assert held.open and held.fills == ()
    hold = HoldOver()
    assert hold.hold("XYZ", rules(cfg)).startswith("XYZ held over")
    assert hold.hold("ABC", rules(cfg)).startswith("refused")


def test_trail_tightens_after_0430_and_0615(cfg: Config) -> None:
    from manage.exits import trail_atr  # noqa: PLC0415
    p = pos(cfg)
    r = rules(cfg)
    assert trail_atr(T0 + timedelta(hours=5), p, r) == 1.5                  # 04:00
    assert trail_atr(T0 + timedelta(hours=5, minutes=30), p, r) == 1.0     # 04:30
    assert trail_atr(T0 + timedelta(hours=7, minutes=15), p, r) == 0.6     # 06:15
    assert trail_atr(T0 + timedelta(hours=7, minutes=15), replace(p, hold_over=True), r) == 1.0


def test_exit_signals(cfg: Config) -> None:
    r = rules(cfg)
    p = pos(cfg)
    one = signals(p, ["dump"], 101.0, START, r)
    assert [(f.step, f.qty) for f in one.fills] == [("dump", 5.0)]
    two = signals(p, ["dump", "p_win"], 101.0, START, r)
    assert [(f.step, f.qty) for f in two.fills] == [("signals", 10.0)]
    tight = signals(p, ["regime"], 101.0, START, r)
    assert tight.stop == pytest.approx(101.0 - 0.8 * 2) and tight.fills == ()


def test_partial_exits_round_to_the_lot_and_carry(cfg: Config) -> None:
    p = new_position("XYZ", entry=100.0, qty=7.0, atr=2.0, opened=START, entry_fee=0.7, fee_pct=0.1, r=rules(cfg),
                     lot=1.0)
    p = sell(p, "TP1", 2.8, 102, START)
    assert p.fills[-1].qty == 2.0 and p.carry == pytest.approx(0.8)
    p = sell(p, "TP2", 2.1, 104, START)
    assert p.fills[-1].qty == 2.0 and p.qty == 3.0
    tiny = sell(new_position("XYZ", entry=100.0, qty=7.0, atr=2.0, opened=START, entry_fee=0.7, fee_pct=0.1,
                             r=rules(cfg), lot=1.0), "dump", 0.5, 101, START)
    assert tiny.fills == () and tiny.carry == 0.5


def test_manager_sells_tp1_at_the_bid_moves_the_stop_and_blocks_reentry(cfg: Config) -> None:
    """The live manager on a DryBroker: a closed 1m candle through TP1 sells 40% at the bid, the stop on the
    exchange is replaced new-first at entry + fees; a stop fill closes it and blocks re-entry for 30 min."""
    import asyncio  # noqa: PLC0415

    from agents.flow import Book  # noqa: PLC0415
    from core import db  # noqa: PLC0415
    from exec.dry import DryBroker  # noqa: PLC0415
    from exec.orders import ClientIds, ExecRules  # noqa: PLC0415
    from manage.positions import PositionManager, reentry_block  # noqa: PLC0415

    con = db.connect(":memory:")
    book = {"b": Book(((102.5, 100.0),), ((102.6, 100.0),), START)}
    clock = {"now": START}
    b = DryBroker(ExecRules.from_config(cfg), lambda c: book["b"], lambda: clock["now"], lambda: 0.1, lambda: 0.1,
                  0.0)
    b.held["XYZ"] = 10.0
    stop = asyncio.run(b.stop("XYZ", 10.0, 97.6, client_id="s0"))
    con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, stop_id, fees_usd, night, atr) VALUES "
                "('p1','XYZ',100,10,97.6,?,?,1.0,'2026-11-30',2.0)", (db.iso(START), stop.id))
    con.execute("INSERT INTO candles (coin,tf,ts,o,h,l,c,v) VALUES ('XYZ','1m',?,100,102.3,99.9,102.1,500)",
                (db.iso(START + timedelta(minutes=1)),))
    said: list[str] = []
    m = PositionManager(con, rules(cfg), b, ClientIds(con), lambda: "2026-11-30", lambda c: book["b"],
                        lambda c, s, n: __import__("agents.chart", fromlist=["load_bars"]).load_bars(
                            con, c, "1m", s, n - timedelta(seconds=59)),
                        lambda c, n: [], lambda: 0.1, said.append, lambda k, t: None)
    clock["now"] = now = START + timedelta(minutes=2, seconds=5)
    closed = asyncio.run(m.manage(now))
    assert said[0] == "EXIT XYZ TP1 40% @102.5 +$9.59, stop -> entry" and closed[0].full is False
    assert said[1].startswith("STOP XYZ 100.2 ") and b.orders["s0"].status == "cancelled"
    assert con.execute("SELECT qty, stop FROM positions").fetchone() == (6.0, pytest.approx(100.2))
    book["b"] = Book(((100.0, 100.0),), ((100.1, 100.0),), now)
    b.on_trade("XYZ", 100.1, 100.0, now)                         # through the new stop
    later = now + timedelta(minutes=1)
    closed = asyncio.run(m.manage(later))
    assert closed and closed[0].full and said[-1].startswith("EXIT XYZ stop at entry 60% @100")
    assert reentry_block(con, "XYZ", later + timedelta(minutes=29), timedelta(minutes=30)) is not None
    assert reentry_block(con, "XYZ", later + timedelta(minutes=31), timedelta(minutes=30)) is None
