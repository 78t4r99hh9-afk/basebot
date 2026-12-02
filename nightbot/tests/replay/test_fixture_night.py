"""Page 3 test: a fixture night of real 1m data replays to the same rows twice."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from conftest import T0, FakeExchange, load_fixture
from core import data, db
from core.bus import Bus
from core.clock import ReplayClock, from_ms
from core.config import Config
from core.ws import Feed, FeedSettings


def replay_night(cfg: Config, rows: list[list[float]]) -> tuple[list[Any], list[Any]]:
    con = db.connect(":memory:")
    clock = ReplayClock(T0)
    feed = Feed(FakeExchange(), con, Bus(), clock, FeedSettings.from_config(cfg), ("SOL",),
                data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))
    for c in data.ohlcv_rows("SOL", rows, "fixture"):
        clock.set(c["ts"] + timedelta(minutes=1))
        feed.stale.tick("SOL", clock.now())
        feed.store_candle(c)
        feed.check_stale()
    candles = con.execute("SELECT * FROM candles ORDER BY tf, ts").fetchall()
    events = [(e.kind, e.ts, e.data) for e in feed.bus.drain()]
    return candles, events


def test_real_night_replays_identically(cfg: Config) -> None:
    rows = load_fixture("night_sol_1m.json")["rows"]
    first, second = replay_night(cfg, rows), replay_night(cfg, rows)
    assert first == second
    candles = first[0]
    by_tf = {tf: sum(1 for c in candles if c[1] == tf) for tf in ("1m", "5m", "15m", "1h")}
    assert by_tf == {"1m": len(rows), "5m": 96, "15m": 32, "1h": 8}
    assert from_ms(rows[0][0]) == T0
