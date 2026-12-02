"""Page 3 data rules: candles from trades, no guessed candles, bad ticks, stale coins, symbols."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from conftest import T0, load_fixture
from core import data
from core.clock import from_ms
from core.ws import book_row


def trade(sec: float, px: float, qty: float = 1.0) -> tuple[Any, float, float]:
    return T0 + timedelta(seconds=sec), px, qty


def test_first_partial_minute_is_dropped_and_minute_closes_on_next_trade() -> None:
    b = data.CandleBuilder("XYZ", "test")
    assert b.add(*trade(30, 10.0)) == []          # 07:00 is partial: dropped
    assert b.add(*trade(61, 11.0)) == []          # 07:01 opens
    assert b.add(*trade(90, 13.0, 2)) == []
    assert b.add(*trade(100, 9.0)) == []
    closed = b.add(*trade(121, 12.0))             # 07:02 closes 07:01
    assert len(closed) == 1
    c = closed[0]
    assert (c["ts"], c["o"], c["h"], c["l"], c["c"], c["v"]) == (T0 + timedelta(minutes=1), 11, 13, 9, 9, 4)


def test_flush_waits_for_grace_and_late_trades_are_ignored() -> None:
    b = data.CandleBuilder("XYZ", "test")
    b.add(*trade(0, 10.0))
    b.add(*trade(65, 10.0))
    assert b.flush(T0 + timedelta(seconds=121), grace_s=2) == []
    assert len(b.flush(T0 + timedelta(seconds=122), grace_s=2)) == 1
    assert b.add(*trade(70, 99.0)) == []          # late trade for a closed minute: ignored
    assert b.cur is None


def test_builder_matches_exchange_candles_on_real_trades() -> None:
    fx = load_fixture("trades_eth.json")
    b = data.CandleBuilder("ETH", "test")
    closed = []
    for t in sorted(fx["trades"], key=lambda t: t["timestamp"]):
        closed += b.add(from_ms(t["timestamp"]), t["price"], t["amount"])
    rest = {from_ms(r[0]): r for r in fx["candles"]}
    for c in closed:                               # full minutes only (first minute is dropped)
        r = rest[c["ts"]]
        assert (c["o"], c["h"], c["l"], c["c"]) == (r[1], r[2], r[3], r[4])
        assert abs(c["v"] - r[5]) < 1e-6


def test_aggregate_never_fills_missing_minutes() -> None:
    rows = [{"ts": T0 + timedelta(minutes=m), "o": m, "h": m + 1, "l": m - 1, "c": m, "v": 1.0}
            for m in (0, 1, 3, 4)]                 # minute 2 missing
    out = data.aggregate(rows, "5m", "XYZ")
    assert len(out) == 1
    assert (out[0]["o"], out[0]["h"], out[0]["l"], out[0]["c"], out[0]["v"]) == (0, 5, -1, 4, 4.0)


def test_bucket_start() -> None:
    ts = T0 + timedelta(minutes=47, seconds=12)
    assert data.bucket_start(ts, "15m") == T0 + timedelta(minutes=45)
    assert data.bucket_start(ts, "1h") == T0


def test_bad_tick_is_dropped_only_without_volume() -> None:
    g = data.TickGuard(jump_pct=8.0)
    assert g.ok("XYZ", 100.0, 0.0)
    assert not g.ok("XYZ", 109.0, 0.0)            # +9% with no volume: bad tick
    assert g.ok("XYZ", 109.0, 5.0)                # same jump with real volume: real
    assert g.ok("XYZ", 110.0, 0.0)


def test_gap_makes_coin_stale_until_three_clean_minutes() -> None:
    s = data.Staleness(gap_s=90, clean_min=3)
    for sec in range(0, 300, 30):
        s.tick("XYZ", T0 + timedelta(seconds=sec))
    assert not s.is_stale("XYZ", T0 + timedelta(seconds=290))
    assert s.is_stale("XYZ", T0 + timedelta(seconds=270 + 91))     # gap over 90 s
    back = T0 + timedelta(seconds=600)
    s.tick("XYZ", back)
    for sec in range(30, 180, 30):
        s.tick("XYZ", back + timedelta(seconds=sec))
        assert s.is_stale("XYZ", back + timedelta(seconds=sec))     # not yet 3 clean minutes
    s.tick("XYZ", back + timedelta(seconds=180))
    assert not s.is_stale("XYZ", back + timedelta(seconds=180))


def test_never_seen_coin_is_stale() -> None:
    assert data.Staleness(90, 3).is_stale("XYZ", T0)


def test_duplicate_trade_ids_counted_once() -> None:
    seen = data.SeenIds(size=2)
    assert seen.first_time("a") and not seen.first_time("a")
    assert seen.first_time("b") and seen.first_time("c")
    assert seen.first_time("a")                    # forgotten after size ids


def test_coin_name_is_upper_base_and_mapped() -> None:
    m = {"base": "weth", "id": "WETH-USD"}
    assert data.coin_of(m, {}) == "WETH"
    assert data.coin_of(m, {"WETH": "ETH"}) == "ETH"


def test_symbol_row_takes_precision_from_exchange() -> None:
    m = {"id": "SOL-USD", "precision": {"price": 0.01, "amount": 1e-08},
         "limits": {"amount": {"min": 1e-08}, "cost": {"min": 1.0}},
         "info": {"status": "online", "new_at": "2023-01-01T00:00:00Z"}}
    row = data.symbol_row("SOL", m, T0)
    assert (row["price_step"], row["qty_step"], row["min_usd"], row["status"]) == (0.01, 1e-08, 1.0, "online")


def test_book_row_depth_within_band() -> None:
    book = {"bids": [[99.5, 10], [98.0, 100]], "asks": [[100.5, 10], [102.0, 100]]}
    row = book_row("XYZ", book, T0, band_pct=1.0, source="test")
    assert row is not None
    assert (row["depth_bid"], row["depth_ask"]) == (995.0, 1005.0)
    assert round(row["spread_pct"], 6) == 1.0
    assert book_row("XYZ", {"bids": [], "asks": []}, T0, 1.0, "test") is None


def test_bad_candles_are_dropped_not_repaired() -> None:
    ms = int(T0.timestamp() * 1000)
    raw: list[list[Any]] = [
        [ms, 10, 11, 9, 10.5, 3.0],
        [ms + 60000, 85228.54, 85255.63, 85216.35, 85224.97, None],   # real Coinbase row, 2026-10-02
        [ms + 120000, 10, 9, 9.5, 10, 1.0],                           # high below open
        [ms + 180000, 0, 1, 0, 1, 1.0],                               # zero price
    ]
    rows = data.ohlcv_rows("XYZ", raw, "test")
    assert [r["ts"] for r in rows] == [T0]
