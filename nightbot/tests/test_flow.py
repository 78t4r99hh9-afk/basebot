"""Page 8 Order Flow: spoof walls, slippage by walking the book, vetoes, size-aware, night profile."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from test_ws import make_feed

from agents.base import Ctx
from agents.flow import BookWatch, FlowRules, OrderFlow, read_book, snapshot, walk
from conftest import T0, FakeExchange
from core import db
from core.config import Config

FEE = 0.05          # % per side, low on purpose so cost tests isolate one thing at a time


def rules(cfg: Config) -> FlowRules:
    return FlowRules.from_config(cfg)


def deep_book(scale: float = 1.0, wall: float | None = None) -> dict[str, Any]:
    """Mid 100, spread 0.02%, 40 levels per side 0.05 apart, $5k each times `scale`. Optional bid wall at 99.5."""
    bids = [[round(99.99 - i * 0.05, 2), 50 * scale] for i in range(40)]
    asks = [[round(100.01 + i * 0.05, 2), 50 * scale] for i in range(40)]
    if wall:
        bids = [[p, wall if p == 99.49 else q] for p, q in bids]
    return {"bids": bids, "asks": asks}


def vote(cfg: Config, view: Any, *, size: float | None = None, fee: float = FEE, profile: Any = None,
         now: Any = T0) -> Any:
    return OrderFlow(rules(cfg)).run(Ctx("X", now, {"flow": view, "size_usd": size, "fee_pct": fee,
                                                    "flow_profile": profile}))


def watched(cfg: Config, book: dict[str, Any]) -> BookWatch:
    w = BookWatch(rules(cfg))
    w.on_book("X", book, T0 - timedelta(seconds=30))
    w.on_book("X", book, T0)
    return w


def test_slippage_for_500_2k_10k_matches_hand_calculation() -> None:
    asks = [(100.0, 10.0), (100.5, 20.0), (101.0, 100.0)]          # $1,000 / $2,010 / $10,100
    assert walk(asks, 500) == pytest.approx(0.0)
    coins_2k = 10 + 1000 / 100.5
    assert walk(asks, 2000) == pytest.approx((2000 / coins_2k / 100 - 1) * 100)            # 0.2494 %
    coins_10k = 10 + 20 + (10000 - 1000 - 2010) / 101
    assert walk(asks, 10000) == pytest.approx((10000 / coins_10k / 100 - 1) * 100)         # 0.7984 %
    assert walk(asks, 20000) is None                                                       # book too thin


def test_fake_wall_is_flagged_and_ignored_in_depth(cfg: Config) -> None:
    w = BookWatch(rules(cfg))
    t = T0 - timedelta(minutes=5)
    for k in range(2):                                   # a $500k bid wall appears and vanishes in 8 s, twice
        w.on_book("X", deep_book(wall=5000), t + timedelta(seconds=60 * k))
        w.on_book("X", deep_book(), t + timedelta(seconds=60 * k + 8))
    w.on_book("X", deep_book(wall=5000), T0 - timedelta(seconds=30))     # back a third time, 30 s old now
    w.on_book("X", deep_book(wall=5000), T0)
    view = w.view("X", T0)
    assert view is not None and view["spoofs"] == 1 and 99.49 in view["ignore_bid"]
    clean = read_book(watched(cfg, deep_book()).view("X", T0) or {}, [500.0], FEE, rules(cfg))
    spoofed = read_book(view, [500.0], FEE, rules(cfg))
    assert spoofed.depth_bid == pytest.approx(clean.depth_bid - 99.49 * 50)        # wall level dropped entirely
    assert "1 spoof wall(s) ignored" in vote(cfg, view).reasons


def test_wall_that_scrolls_out_or_gets_traded_through_is_not_a_spoof(cfg: Config) -> None:
    w = BookWatch(rules(cfg))
    t = T0 - timedelta(minutes=5)
    moved = {"bids": [[p, q] for p, q in deep_book()["bids"] if p > 99.6], "asks": deep_book()["asks"]}
    for k in range(3):
        w.on_book("X", deep_book(wall=5000), t + timedelta(seconds=60 * k))
        w.on_book("X", moved, t + timedelta(seconds=60 * k + 5))          # 99.49 now outside the visible book
    w.on_book("X", deep_book(wall=5000), t + timedelta(seconds=200))
    traded = {"bids": [[round(p - 0.6, 2), q] for p, q in deep_book()["bids"]], "asks": deep_book()["asks"]}
    w.on_book("X", traded, t + timedelta(seconds=205))                  # best bid fell below the wall: it was hit
    view = w.view("X", T0)
    assert view is not None and view["spoofs"] == 0


def test_wall_younger_than_10s_never_counts(cfg: Config) -> None:
    w = BookWatch(rules(cfg))
    w.on_book("X", deep_book(), T0 - timedelta(seconds=30))
    w.on_book("X", deep_book(wall=5000), T0 - timedelta(seconds=4))
    young = w.view("X", T0)
    assert young is not None and 99.49 in young["ignore_bid"] and young["spoofs"] == 0
    old = w.view("X", T0 + timedelta(seconds=11))
    assert old is not None and 99.49 not in old["ignore_bid"]


def test_coin_without_perps_still_gets_a_score(cfg: Config) -> None:
    v = vote(cfg, watched(cfg, deep_book(scale=10)).view("X", T0), size=2000)
    assert not v.veto and 0 < v.score <= 1
    assert v.levels["funding_8h"] is None and v.levels["oi_1h_chg"] is None
    f = read_book(watched(cfg, deep_book(scale=10)).view("X", T0) or {}, [2000.0], FEE, rules(cfg))
    balance = (f.ratio - 1) / (1.5 - 1) / 2 + 0.5                      # ratio 1 = middle, 1.5x bids = full
    expect = 0.35 * balance + 0.25 * (1 - f.spread_pct / 0.25) + 0.20 * 0.5 + 0.20 * 0.5
    assert v.score == pytest.approx(expect, abs=1e-4)


@pytest.mark.parametrize(("book", "size", "fee", "why"), [
    ({"bids": [[99.7, 1e4]], "asks": [[100.3, 1e4]]}, 500, FEE, "spread"),
    (deep_book(scale=0.3), 500, FEE, "thin book"),
    (deep_book(scale=1), 60_000, FEE, "slippage"),
    (deep_book(scale=10), 500, 0.6, "cost to trade"),
])
def test_vetoes(cfg: Config, book: dict[str, Any], size: float, fee: float, why: str) -> None:
    v = vote(cfg, watched(cfg, book).view("X", T0), size=size, fee=fee)
    assert v.veto and any(r.startswith(why) for r in v.reasons)


def test_size_aware_says_what_size_would_pass(cfg: Config) -> None:
    view = watched(cfg, deep_book(scale=4)).view("X", T0)            # $20k a level, depth $400k each side
    small, big = vote(cfg, view, size=500), vote(cfg, view, size=200_000)
    assert not small.veto
    assert big.veto and "ok up to $10,000: resize instead of skip" in big.reasons
    assert big.levels["max_ok_usd"] == 10_000


def test_book_older_than_3s_is_not_trusted(cfg: Config) -> None:
    view = watched(cfg, deep_book(scale=10)).view("X", T0)
    v = vote(cfg, view, now=T0 + timedelta(seconds=4))
    assert v.score == 0.0 and not v.veto and "not trusted" in v.reasons[0]


def test_book_thinner_than_its_night_profile_scores_x08(cfg: Config) -> None:
    view = watched(cfg, deep_book(scale=10)).view("X", T0)
    normal = vote(cfg, view, size=2000)
    usual_depth = normal.levels["depth_1pct_usd"][0] / 0.5            # tonight is half its usual depth
    thin = vote(cfg, view, size=2000, profile=(0.02, usual_depth))
    assert thin.score == pytest.approx(normal.score * 0.8, abs=1e-4)


def test_feed_hands_every_book_update_to_the_hook(cfg: Config) -> None:
    feed = make_feed(cfg, FakeExchange())
    seen: list[Any] = []
    feed.book_hooks.append(lambda coin, book, now: seen.append(snapshot(book, now)))
    for _ in range(3):                                                # db rows are throttled to 1/s, hooks are not
        feed.on_book("XYZ", deep_book(), "test")
    assert len(seen) == 3 and db.counts(feed.con)["book"] == 1


def test_maker_style_pays_maker_fees_only(cfg: Config) -> None:
    """Owner chose C (2026-12-03): post-only limit orders. Cost = maker fee in + out; no spread, no book walk."""
    view = watched(cfg, deep_book(scale=10)).view("X", T0)
    maker = OrderFlow(rules(cfg)).run(Ctx("X", T0, {"flow": view, "size_usd": 2000, "fee_pct": 0.1,
                                                     "order_style": "maker"}))
    assert maker.levels["cost_rt_pct"] == pytest.approx(0.2) and not maker.veto
    entry_tier = OrderFlow(rules(cfg)).run(Ctx("X", T0, {"flow": view, "size_usd": 2000, "fee_pct": 0.5,
                                                          "order_style": "maker"}))
    assert entry_tier.veto and "cost to trade 1.00% > 0.35% round trip" in entry_tier.reasons
