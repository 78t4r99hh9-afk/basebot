"""Page 3 websocket rules: drop -> REST fallback, ONE message per outage, dedupe, resumable backfill."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest

from conftest import T0, FakeExchange
from core import data, db
from core.bus import Bus
from core.clock import ReplayClock
from core.config import Config
from core.ws import Feed, FeedSettings

MS0 = int(T0.timestamp() * 1000)


def make_feed(cfg: Config, ex: Any, clock: ReplayClock | None = None) -> Feed:
    return Feed(ex, db.connect(":memory:"), Bus(), clock or ReplayClock(T0),
                FeedSettings.from_config(cfg), ["XYZ"],
                data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))


def tr(i: int, sec: float, px: float = 100.0) -> dict[str, Any]:
    return {"id": str(i), "timestamp": MS0 + sec * 1000, "price": px, "amount": 1.0, "side": "buy"}


def test_many_ws_failures_push_one_message(cfg: Config) -> None:
    errs = [ConnectionError("drop")] * 5
    ex = FakeExchange(trades=[*errs, [tr(1, 61)]])
    feed = make_feed(cfg, ex)
    try:
        asyncio.run(feed.trades_loop("XYZ"))
    except asyncio.CancelledError:
        pass
    kinds = [e.kind for e in feed.bus.drain()]
    assert kinds.count("ws_down") == 1
    assert kinds.count("ws_up") == 1
    assert feed.clock.now() == T0 + timedelta(seconds=5 * cfg.get("data.ws_fallback_rest_s"))


def test_rest_fallback_stores_closed_candles_only(cfg: Config) -> None:
    rows = [[MS0 + m * 60000, 1, 2, 0.5, 1.5, 10] for m in range(3)]
    ex = FakeExchange(ohlcv={"XYZ/USD": rows})
    clk = ReplayClock(T0)
    feed = make_feed(cfg, ex, clk)
    clk.set(T0 + timedelta(minutes=2, seconds=30))     # minute 2 still open
    asyncio.run(feed.rest_poll())
    got = feed.con.execute("SELECT ts, source FROM candles WHERE tf='1m' ORDER BY ts").fetchall()
    assert [s for _, s in got] == ["coinbase.rest", "coinbase.rest"]
    assert feed.con.execute("SELECT source FROM book").fetchone()[0] == "coinbase.rest"


def test_duplicate_trades_are_counted_once(cfg: Config) -> None:
    feed = make_feed(cfg, FakeExchange())
    for t in (tr(1, 0), tr(2, 61), tr(2, 61), tr(3, 62), tr(4, 125)):
        feed.on_trade("XYZ", t)
    v = feed.con.execute("SELECT v FROM candles WHERE tf='1m'").fetchone()[0]
    assert v == 2.0


def test_bad_book_tick_dropped_and_logged(cfg: Config) -> None:
    clk = ReplayClock(T0)
    feed = make_feed(cfg, FakeExchange(), clk)
    feed.on_book("XYZ", {"bids": [[99.9, 10]], "asks": [[100.1, 10]]}, "test")
    clk.set(T0 + timedelta(seconds=5))
    feed.on_book("XYZ", {"bids": [[119.9, 10]], "asks": [[120.1, 10]]}, "test")
    assert db.counts(feed.con)["book"] == 1
    assert [e.kind for e in feed.bus.drain()] == ["book", "bad_tick"]


def test_stale_and_fresh_events_fire_once_per_change(cfg: Config) -> None:
    clk = ReplayClock(T0)
    feed = make_feed(cfg, FakeExchange(), clk)
    feed.check_stale()                                         # baseline: stale (never seen)
    for sec in range(0, 200, 20):
        clk.set(T0 + timedelta(seconds=sec))
        feed.stale.tick("XYZ", feed.clock.now())
        feed.check_stale()
    clk.set(T0 + timedelta(seconds=400))
    feed.check_stale()
    assert [e.kind for e in feed.bus.drain()] == ["fresh", "stale"]


def test_higher_timeframes_built_when_bucket_closes(cfg: Config) -> None:
    feed = make_feed(cfg, FakeExchange())
    for m in range(5):
        feed.store_candle({"coin": "XYZ", "tf": "1m", "ts": T0 + timedelta(minutes=m), "o": m, "h": m,
                           "l": m, "c": m, "v": 1.0, "source": "test"})
    row = feed.con.execute("SELECT o, c, v FROM candles WHERE tf='5m'").fetchone()
    assert row == (0, 4, 5.0)


def test_backfill_resumes_where_it_stopped(cfg: Config) -> None:
    con = db.connect(":memory:")
    now = T0 + timedelta(hours=10)
    rows: list[list[float]] = [[MS0 + m * 60000, 1, 1, 1, 1, 1] for m in range(600)]
    ex = FakeExchange(ohlcv={"XYZ/USD": rows})
    db.backfill_mark(con, "XYZ", T0 + timedelta(hours=5))      # a previous run got to 12:00
    asyncio.run(data.backfill(ex, con, ReplayClock(now), coins=["XYZ"], quote="USD", days=1,
                              tfs=["5m", "1h"]))
    first_since = int(ex.calls[0].split()[-1])
    assert first_since == MS0 + 300 * 60000                    # resumed, did not start a day back
    assert db.backfill_done_until(con, "XYZ") == now
    assert con.execute("SELECT COUNT(*) FROM candles WHERE tf='1h'").fetchone()[0] == 5


class DiesAfter(FakeExchange):
    """Answers n candle requests, then the connection dies (Ctrl-C, shortlist change, network)."""

    def __init__(self, n: int, **kw: Any) -> None:
        super().__init__(**kw)
        self.left = n

    async def fetch_ohlcv(self, sym: str, tf: str, since: int | None = None, limit: int = 300) -> Any:
        self.left -= 1
        if self.left < 0:
            raise asyncio.CancelledError
        return await super().fetch_ohlcv(sym, tf, since, limit)


def test_interrupted_backfill_keeps_higher_timeframes(cfg: Config) -> None:
    """Found in step 7: a backfill cut short left 1m rows with no 5m/15m/1h above them, for good."""
    con = db.connect(":memory:")
    rows: list[list[float]] = [[MS0 + m * 60000, 1, 1, 1, 1, 1] for m in range(600)]
    clock = ReplayClock(T0 + timedelta(hours=10))
    db.backfill_mark(con, "XYZ", T0)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(data.backfill(DiesAfter(1, ohlcv={"XYZ/USD": rows}), con, clock, coins=["XYZ"], quote="USD",
                                  days=1, tfs=["5m", "1h"]))
    assert con.execute("SELECT COUNT(*) FROM candles WHERE tf='1h' AND coin='XYZ'").fetchone()[0] == 5
    asyncio.run(data.backfill(FakeExchange(ohlcv={"XYZ/USD": rows}), con, clock, coins=["XYZ"], quote="USD",
                              days=1, tfs=["5m", "1h"]))
    assert con.execute("SELECT COUNT(*) FROM candles WHERE tf='1h' AND coin='XYZ'").fetchone()[0] == 10
    assert con.execute("SELECT COUNT(*) FROM candles WHERE tf='5m' AND coin='XYZ'").fetchone()[0] == 120


def test_partial_bucket_is_not_built(cfg: Config) -> None:
    feed = make_feed(cfg, FakeExchange())
    for m in range(57, 66):                                    # watching starts at 07:57
        feed.store_candle({"coin": "XYZ", "tf": "1m", "ts": T0 + timedelta(minutes=m), "o": m, "h": m,
                           "l": m, "c": m, "v": 1.0, "source": "test"})
    tfs = dict(feed.con.execute("SELECT tf, COUNT(*) FROM candles GROUP BY tf").fetchall())
    assert tfs == {"1m": 9, "5m": 1}                           # 08:00-08:05 only; no 07:xx hour, no 15m yet


def test_exchange_candle_replaces_trade_built_candle(cfg: Config) -> None:
    rows = [[MS0 + 60000, 100, 105, 95, 101, 3.0]]
    clk = ReplayClock(T0)
    feed = make_feed(cfg, FakeExchange(ohlcv={"XYZ/USD": rows}), clk)
    for t in (tr(1, 0), tr(2, 61, 100), tr(3, 62, 104), tr(4, 63, 101), tr(5, 125)):
        feed.on_trade("XYZ", t)
    assert feed.con.execute("SELECT h, source FROM candles WHERE tf='1m'").fetchone() == (104, "coinbase.ws")
    clk.set(T0 + timedelta(minutes=2, seconds=6))
    asyncio.run(feed.rest_poll(book=False))
    row = feed.con.execute("SELECT h, source FROM candles WHERE tf='1m'").fetchone()
    assert row == (105, "coinbase.rest")
    assert db.counts(feed.con)["book"] == 0
