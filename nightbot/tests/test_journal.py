"""Page 16: a night with known trades gives a known scorecard; a skipped setup that would have won is counted in
"missed"; the review never has more than 8 lines and never blames the market; one PnL formula everywhere."""

from __future__ import annotations

import asyncio
import gzip
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agents.chart import Bar
from agents.flow import Book
from conftest import T0
from core import db
from core.config import Config
from core.pnl import pnl
from exec import Executor
from exec.dry import DryBroker
from exec.orders import ExecRules
from manage.exits import ExitRules
from manage.positions import PositionManager
from report import journal, review

NIGHT = "2026-11-30"
T1, T2 = T0 + timedelta(hours=1), T0 + timedelta(hours=2)


def bars(coin_moves: dict[str, list[tuple[datetime, float, float]]]) -> review.Candles:
    """15m: flat with a 2.0 range (ATR 2); 1m: the given (ts, high, low) after the vote."""
    def get(coin: str, tf: str, since: datetime, until: datetime) -> list[Bar]:
        if tf == "15m":
            out = [Bar(T0 - timedelta(minutes=15 * k), 100, 101, 99, 100, 1) for k in range(40, 0, -1)]
            out += [Bar(T0 + timedelta(minutes=15 * k), 100, 101, 99, 100, 1) for k in range(20)]
        else:
            out = [Bar(t, 100, h, lo, 100, 1) for t, h, lo in coin_moves.get(coin, [])]
        return [b for b in out if since <= b.ts < until]
    return get


MOVES = {"XYZ": [(T1, 100.5, 99.5), (T1 + timedelta(minutes=1), 102.1, 100.0)],          # +1 ATR first: right
         "ABC": [(T2, 100.5, 99.5), (T2 + timedelta(minutes=1), 100.4, 97.9)],           # -1 ATR first: wrong
         "SOL": [(T1, 100.2, 99.9), (T1 + timedelta(minutes=1), 104.5, 100.0)]}          # skipped, would have won


def vote(con: Any, t: datetime, coin: str, agent: str, score: float, levels: str | None = None) -> None:  # noqa: PLR0917
    con.execute("INSERT INTO votes (night, ts, coin, agent, score, veto, reasons, ms, regime, config_hash, levels) "
                "VALUES (?,?,?,?,?,0,'[]',1,'TREND','h',?)", (NIGHT, db.iso(t), coin, agent, score, levels))


def known_night() -> Any:
    con = db.connect(":memory:")
    for agent in ("03 Whale", "04 Chart", "05 Flow"):
        vote(con, T1, "XYZ", agent, 0.8)
        vote(con, T1 + timedelta(seconds=5), "XYZ", agent, 0.8)                 # the same YES 5 s later
    for agent, s in (("05 Flow", 0.7), ("06 Forecast", 0.9), ("04 Chart", 0.2)):
        vote(con, T2, "ABC", agent, s)
    vote(con, T1, "SOL", "04 Chart", 0.9, json.dumps({"grade": "A"}))
    con.execute("INSERT INTO decisions (night, ts, coin, action, wscore, why, size_usd, config_hash) VALUES "
                "(?,?,'SOL','SKIP',0,'Risk veto: fees + slippage 1.20% = 44% of the stop (max 25%)',0,'h')",
                (NIGHT, db.iso(T1)))
    return con


def test_known_trades_give_a_known_scorecard(cfg: Config) -> None:
    r = review.ReviewRules.from_config(cfg)
    con = known_night()
    out = review.Outcomes(bars(MOVES), r)
    card = review.scorecard(con, out, T0, T0 + timedelta(hours=8), r)
    got = {a: (c.yes, c.right) for a, c in card.items()}
    assert got == {"03 Whale": (1, 1), "04 Chart": (2, 2), "05 Flow": (2, 1), "06 Forecast": (1, 0)}
    assert card["05 Flow"].precision == 0.5
    lines = review.scorecard_lines(card, card, r.days)
    assert lines[3].split()[:5] == ["05", "Flow", "2", "1", "0.50"]


def test_a_skipped_setup_that_would_have_won_is_missed(cfg: Config) -> None:
    r = review.ReviewRules.from_config(cfg)
    con = known_night()
    skips = journal.setups(con, NIGHT)
    assert [(s[1], s[2]) for s in skips] == [("SOL", "Risk")]
    miss = review.missed(skips, review.Outcomes(bars(MOVES), r))
    assert len(miss) == 1 and miss[0].coin == "SOL" and miss[0].by == "Risk" and miss[0].best_atr >= 1
    lines, tip = review.review([], skips, miss, {}, [], weights={}, r=r)
    assert lines[0] == "No trades. 1 setups skipped, 1 of them went +1 ATR before -1 ATR."
    assert lines[1].startswith("Missed: SOL at 00:00 went +") and "stopped by Risk" in lines[1]
    assert tip == "no change."


def trade(coin: str, r_: float, yes: tuple[str, ...] = ("04 Chart",)) -> journal.Trade:
    return journal.Trade(f"{NIGHT}-{coin}-x", coin, T1, T2, 100, 1, r_ * 10, r_, 1, 10, "stop", "TREND", yes)


def test_the_review_never_has_more_than_8_lines_and_never_blames_the_market(cfg: Config) -> None:
    r = review.ReviewRules.from_config(cfg)
    ts = [trade(f"C{k}", (k - 5) / 3) for k in range(12)]
    long = {"04 Chart": review.Card("04 Chart", 10, 3), "05 Flow": review.Card("05 Flow", 10, 8)}
    drifts = [(f"0{k} X", 0.2, 0.6) for k in range(3, 9)]
    miss = [review.Missed(T1, "SOL", "Risk", "Risk veto: fees", 2.0)]
    lines, tip = review.review(ts, [(T1, "SOL", "Risk", "Risk veto: fees")], miss, long, drifts,
                               weights={"03": 1.0}, r=r)
    assert len(lines) == r.max_lines == 8 and lines[-1] == f"Suggestion: {tip}"
    assert tip.startswith("lower X's weight 1.00 -> 0.85") and tip.endswith("Reply ok or no.")
    text = " ".join(lines).lower()
    assert "market" not in text and "unlucky" not in text
    assert lines[1].startswith("Didn't: C0 -1.67 R (stop): Chart should have stopped it (0.30")


def test_drift_alarm_at_15_points(cfg: Config) -> None:
    r = review.ReviewRules.from_config(cfg)
    short = {"05 Flow": review.Card("05 Flow", 10, 4), "04 Chart": review.Card("04 Chart", 10, 6)}
    long = {"05 Flow": review.Card("05 Flow", 100, 58), "04 Chart": review.Card("04 Chart", 100, 70)}
    assert review.drift(short, long, r) == [("05 Flow", 0.4, 0.58)]


def test_night_numbers_and_files(cfg: Config, tmp_path: Path) -> None:
    ts = [trade("XYZ", 0.89), trade("ABC", -0.82), trade("DEF", 1.2)]
    skips = [(T1, "SOL", "Risk", "w"), (T1, "ETH", "Risk", "w"), (T2, "ADA", "Flow", "w")]
    n = journal.numbers(ts, skips, 1000.0)
    assert (n.trades, n.wins, n.losses, n.net_usd, n.total_r) == (3, 2, 1, 12.7, 1.27)
    assert (n.avg_win_r, n.avg_loss_r, n.best, n.worst) == (1.04, -0.82, "DEF +1.20 R", "ABC -0.82 R")
    assert n.skips_by == (("Risk", 2), ("Flow", 1)) and n.max_open_risk_pct == 3.0
    con = known_night()
    files = journal.write_files(con, NIGHT, tmp_path, nums=n, ts=ts, review=["Suggestion: no change."])
    assert [f.name for f in files] == [f"{NIGHT}.md", f"{NIGHT}.csv", f"{NIGHT}.json"]
    assert "skips         3 (Risk 2, Flow 1)" in files[0].read_text()
    assert files[1].read_text().count("\n") == 4
    assert len(json.loads(files[2].read_text())["votes_changed"]) == 7       # the repeats 5 s later are left out


def test_old_journals_are_compressed_never_deleted(tmp_path: Path) -> None:
    (tmp_path / "2026-08-01.md").write_text("old night")
    (tmp_path / "2026-11-30.md").write_text("new night")
    done = journal.compress_old(tmp_path, T0, 90)
    assert [p.name for p in done] == ["2026-08-01.md.gz"]
    assert gzip.decompress((tmp_path / "2026-08-01.md.gz").read_bytes()) == b"old night"
    assert (tmp_path / "2026-11-30.md").exists()


def test_one_pnl_formula_everywhere_agrees_to_the_cent(cfg: Config) -> None:
    """Entry on a DryBroker, TP1 and a stop through the position manager; the manager's exit record, the
    positions row and the journal (from the real orders) give the same PnL to the cent."""
    con = db.connect(":memory:")
    book = {"b": Book(((99.98, 50.0),), ((100.02, 50.0),), T0)}
    clock = {"now": T0}

    async def no_sleep(_: float) -> None:
        await asyncio.sleep(0)

    rules = ExecRules.from_config(cfg)
    b = DryBroker(rules, lambda c: book["b"], lambda: clock["now"], lambda: 1.2, lambda: 0.6, 10_000.0,
                  rng=random.Random(1), sleep=no_sleep)
    ex = Executor(con, rules, b, lambda: clock["now"], lambda: NIGHT, lambda k, t: None, lambda: 10_000.0,
                  lambda c: 100.0, lambda c: book["b"], lambda c: None, "DRY", 1.2, mode=lambda: "DRY",
                  sleep=no_sleep)
    from agents.base import Vote  # noqa: PLC0415
    from core.loop import Decision  # noqa: PLC0415
    risk = {"stop": 97.6, "size_usd": 1000.0, "qty": 10.0, "risk_usd": 30.0}
    d = Decision("XYZ", "BUY", 0.9, 1000.0, "A-break", (Vote("09 Risk", "XYZ", "buy", 1.0, False, ("ok",), 0.0,
                                                               levels=risk),))

    async def enter() -> None:
        task = asyncio.create_task(ex.entry(d, risk, T0))
        await asyncio.sleep(0)
        b.on_trade("XYZ", 99.9, 100.0, T0)
        await task

    asyncio.run(enter())
    pid = con.execute("SELECT id FROM positions").fetchone()[0]
    con.execute("INSERT INTO candles (coin,tf,ts,o,h,l,c,v) VALUES ('XYZ','1m',?,100,102.5,99.9,102.1,500)",
                (db.iso(T0 + timedelta(minutes=1)),))
    from agents.chart import load_bars  # noqa: PLC0415
    m = PositionManager(con, ExitRules.from_config(cfg), b, ex.ids, lambda: NIGHT, lambda c: book["b"],
                        lambda c, s, n: load_bars(con, c, "1m", s, n - timedelta(seconds=59)), lambda c, n: [],
                        lambda: 1.2, lambda s: None, lambda *a: None)
    clock["now"] = T0 + timedelta(minutes=2, seconds=5)
    book["b"] = Book(((102.4, 50.0),), ((102.5, 50.0),), clock["now"])
    asyncio.run(m.manage(clock["now"]))
    book["b"] = Book(((99.0, 50.0),), ((99.1, 50.0),), clock["now"])
    b.on_trade("XYZ", 99.5, 100.0, clock["now"])                              # through the stop at entry + fees
    clock["now"] += timedelta(minutes=1)
    asyncio.run(m.manage(clock["now"]))
    row = con.execute("SELECT pnl_usd, exit_why FROM positions WHERE id=?", (pid,)).fetchone()
    rec = json.loads(con.execute("SELECT text FROM journal WHERE kind='exit_record'").fetchone()[0])
    got = journal.trades(con, NIGHT, over=0.5)
    orders = con.execute("SELECT side, filled, avg_px, fee_usd FROM orders WHERE filled>0").fetchall()
    by_hand = pnl([(q, px) for s, q, px, _ in orders if s == "buy"], [(q, px) for s, q, px, _ in orders if s == "sell"],
                  sum(f for *_, f in orders))
    assert row[1] == "stop at entry" and len(got) == 1
    assert round(by_hand, 2) == row[0] == rec["pnl_usd"] == got[0].pnl_usd
    assert got[0].r == pytest.approx(round(by_hand / (30.0 * got[0].qty / 10.0), 2))


def test_stopper_names_the_agent() -> None:
    assert journal.stopper("Risk veto: fees") == "Risk"
    assert journal.stopper("0.05 < 0.6, lowest Whale: 0 buys") == "Whale"
    assert journal.stopper("skipped 3 min ago: no trade for 12 more min") == "cooldown"
