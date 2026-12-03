"""Page 5 Scanner tests: drops, score, shortlist size and flicker."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agents.scanner import Product, Scanner, ScanRules, Scored, Shortlist, features, filter_universe, score
from conftest import T0, FakeExchange
from core.config import Config


@pytest.fixture
def rules(cfg: Config) -> ScanRules:
    return ScanRules.from_config(cfg)


def prod(coin: str, **kw: Any) -> Product:
    base: dict[str, Any] = {"coin": coin, "price": 10.0, "bid": 9.99, "ask": 10.01, "vol24_usd": 20e6,
                            "high24": 11.0, "low24": 9.0, "listed": T0 - timedelta(days=400), "flags": ()}
    return Product(**(base | kw))


def test_stablecoin_new_listing_and_thin_coin_all_dropped(rules: ScanRules) -> None:
    products = [
        prod("USDT"), prod("NEWX", listed=T0 - timedelta(days=3)), prod("THIN", vol24_usd=2.9e6),
        prod("WIDE", bid=9.9, ask=10.1), prod("HALT", flags=("cancel_only",)), prod("BTC"), prod("BTCUP"),
        prod("JUP"), prod("S"), prod("SUP"), prod("GOOD")]
    kept, dropped = filter_universe(products, rules, T0)
    assert dropped == {"USDT": "stablecoin", "NEWX": "listed under 14 days", "THIN": "24h volume $2.9M",
                       "WIDE": "spread 2.00%", "HALT": "exchange flag: cancel_only", "BTCUP": "leveraged token"}
    assert [p.coin for p in kept] == ["BTC", "JUP", "S", "SUP", "GOOD"]   # JUP, SUP are not leveraged


def test_score_parts_and_why(rules: ScanRules) -> None:
    s = score(prod("XYZ", price=11.0), vol_ratio=3.1, ret_4h=4.0, btc_ret_4h=1.0, trade_ratio=None, r=rules)
    assert s.parts["vol_surge"] == 1.0 and s.parts["range_break"] == 1.0
    assert s.parts["rel_strength"] == pytest.approx(0.8)
    assert s.score == pytest.approx(0.35 + 0.25 + 0.20 * 0.8)
    assert s.why == "vol x3.1, new 24h high, +3.0% vs BTC 4h"


def test_price_going_up_alone_cannot_score_high(rules: ScanRules) -> None:
    s = score(prod("XYZ", price=11.0), vol_ratio=1.0, ret_4h=30.0, btc_ret_4h=0.0, trade_ratio=1.0, r=rules)
    assert s.score <= rules.weights["range_break"] + rules.weights["rel_strength"]


def test_features() -> None:
    c1h = [[0, 1, 1, 1, 100.0, 10.0]] * 168
    c1m = [[0, 1, 1, 1, 1, 0.5]] * 60
    got = features(c1h, c1m, price=104.0, rs_hours=4)
    assert got is not None and got[0] == 3.0 and got[1] == pytest.approx(4.0)
    assert features(c1h[:3], c1m, 104.0, 4) is None


@settings(max_examples=50)
@given(st.lists(st.lists(st.tuples(st.sampled_from([f"C{i}" for i in range(40)]), st.floats(0, 1)),
                         max_size=40), min_size=1, max_size=30))
def test_shortlist_never_over_12(minutes: list[list[tuple[str, float]]]) -> None:
    sl = Shortlist(size=12, max_entries_h=2)
    for i, ranked in enumerate(minutes):
        uniq = {c: s for c, s in ranked}
        rows = sl.update([Scored(c, s, {}, "") for c, s in sorted(uniq.items(), key=lambda x: -x[1])],
                         T0 + timedelta(minutes=i))
        assert len(rows) <= 12
        assert len({r.coin for r in rows}) == len(rows)


def test_coin_enters_only_twice_per_hour() -> None:
    sl = Shortlist(size=1, max_entries_h=2)
    a, b = Scored("A", 0.9, {}, ""), Scored("B", 0.5, {}, "")
    seq = [[a], [b], [a, b], [b], [a, b], [b]]
    got = [sl.update(r, T0 + timedelta(minutes=i))[0].coin for i, r in enumerate(seq)]
    assert got == ["A", "B", "A", "B", "B", "B"]                    # 3rd entry of A within the hour refused
    assert sl.update([a, b], T0 + timedelta(minutes=61))[0].coin == "A"


def test_scanner_refresh_end_to_end(cfg: Config) -> None:
    hour_ms = int(T0.timestamp() * 1000)
    tick = {"info": {"status": "online", "best_bid_price": "", "best_ask_price": "", "price": "10.5",
                     "high_24h": "10.5", "low_24h": "9", "new_at": "2023-01-01T00:00:00Z"}, "quoteVolume": 9e6}
    tickers = {"BTC/USD": tick, "AAA/USD": tick, "USDC/USD": tick, "CCC/USD": tick | {"quoteVolume": 1e6},
               "WIDE/USD": tick}
    h1 = [[hour_ms - (168 - i) * 3600_000, 10, 10, 10, 10, 100.0] for i in range(168)]
    m1 = [[hour_ms - (60 - i) * 60_000, 10, 10, 10, 10, 5.0] for i in range(61)]
    ohlcv = {f"{c}/USD {tf}": rows for c in ("BTC", "AAA") for tf, rows in (("1h", h1), ("1m", m1))}
    ex = FakeExchange(ohlcv=ohlcv, tickers=tickers)
    ex.books_by_sym["WIDE/USD"] = {"bids": [[9.9, 1]], "asks": [[10.1, 1]]}
    sc = Scanner.from_config(ex, cfg)
    rows = asyncio.run(sc.refresh(T0))
    assert [r.coin for r in rows] == ["AAA", "BTC"]
    assert sc.dropped == {"USDC": "stablecoin", "CCC": "24h volume $1.0M", "WIDE": "spread 2.00%"}
    assert rows[0].why.startswith("vol x3.0, new 24h high")
