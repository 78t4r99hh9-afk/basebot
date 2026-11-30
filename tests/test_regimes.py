"""Regime tagger: rules, switching, and proof that no tag uses its own bar or later data."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from basebot.reflex.bars import Bar
from basebot.regimes.config import load_regime_config
from basebot.regimes.tagger import (
    LiquiditySample,
    Measures,
    Regime,
    _Switch,
    classify,
    tag_series,
)

STEP = 900


@pytest.fixture(scope="module")
def cfg():  # type: ignore[no-untyped-def]
    c = load_regime_config("config.yaml")
    # Same rules, shorter history requirement so synthetic series stay small.
    return c.model_copy(update={"params": c.params.model_copy(update={"min_history_days": 2})})


def _m(**kw: object) -> Measures:
    base = dict(
        bars_before=5000,
        atr_pct_of_price=1.0,
        atr_percentile=40.0,
        atr_percentile_jump=0.0,
        trend_slope_pct_per_bar=0.0,
        drop_from_24h_high_pct=5.0,
        liquidity_change_24h_pct=0.0,
        missing=(),
    )
    base.update(kw)
    return Measures(**base)  # type: ignore[arg-type]


def test_config_is_the_owner_confirmed_file() -> None:
    c = load_regime_config("config.yaml")
    assert c.bar_minutes == 15 and c.confirm_bars == 3
    assert c.min_history_bars == 14 * 96
    assert c.free_fall.liquidity_drop_24h_pct == 30
    assert c.stale_after_bars == 2 and c.max_disagreement_pct == 3


@pytest.mark.parametrize(
    ("kw", "want"),
    [
        ({"liquidity_change_24h_pct": -30.0}, Regime.FREE_FALL),
        ({"liquidity_change_24h_pct": -29.9}, Regime.RANGING),
        ({"drop_from_24h_high_pct": 25.0, "atr_percentile": 90.0}, Regime.FREE_FALL),
        ({"drop_from_24h_high_pct": 25.0, "atr_percentile": 89.0}, Regime.NERVOUS),
        ({"drop_from_24h_high_pct": 40.0, "atr_percentile": 50.0}, Regime.RANGING),
        ({"atr_percentile": 70.0}, Regime.NERVOUS),
        ({"atr_percentile_jump": 25.0}, Regime.NERVOUS),
        ({"trend_slope_pct_per_bar": 0.11}, Regime.CALM),
        ({"trend_slope_pct_per_bar": 0.10}, Regime.RANGING),
        ({"trend_slope_pct_per_bar": -0.10}, Regime.RANGING),
        ({"trend_slope_pct_per_bar": -0.11}, Regime.NERVOUS),
        ({"atr_percentile": 69.9, "trend_slope_pct_per_bar": 0.5}, Regime.CALM),
    ],
)
def test_rules(cfg, kw, want) -> None:  # type: ignore[no-untyped-def]
    assert classify(_m(**kw), cfg)[0] is want


def test_missing_data_is_unknown(cfg) -> None:  # type: ignore[no-untyped-def]
    r, why = classify(_m(missing=("no recent on-chain liquidity reading",)), cfg)
    assert r is Regime.UNKNOWN and "liquidity" in why


def test_switch_safer_is_immediate_riskier_needs_three() -> None:
    sw = _Switch(3)
    seq = [Regime.CALM] * 3 + [Regime.FREE_FALL] + [Regime.CALM] * 2 + [Regime.RANGING, Regime.CALM]
    got = [sw.step(r)[0] for r in seq]
    assert got == [
        Regime.UNKNOWN,
        Regime.UNKNOWN,
        Regime.CALM,  # 3 bars to leave UNKNOWN
        Regime.FREE_FALL,  # safer: immediate
        Regime.FREE_FALL,
        Regime.FREE_FALL,
        Regime.RANGING,  # 3 riskier bars -> safest of them
        Regime.RANGING,  # CALM needs 3 more bars
    ]


def test_streak_resets_on_interruption() -> None:
    sw = _Switch(3)
    for r in [Regime.NERVOUS] * 3:
        sw.step(r)
    assert sw.cur is Regime.NERVOUS
    sw.step(Regime.CALM)
    sw.step(Regime.CALM)
    sw.step(Regime.NERVOUS)  # interruption
    assert sw.step(Regime.CALM)[0] is Regime.NERVOUS


def _synthetic(n: int, seed: int) -> tuple[list[Bar], list[LiquiditySample]]:
    rng = random.Random(seed)
    t0 = int(datetime(2026, 9, 1, tzinfo=UTC).timestamp())
    bars, px = [], 1.0
    for i in range(n):
        regime_vol = 0.004 if (i // 300) % 2 == 0 else 0.03
        drift = 0.002 if (i // 450) % 3 == 0 else (-0.004 if (i // 450) % 3 == 1 else 0)
        o = px
        px = max(1e-9, px * math.exp(drift + rng.gauss(0, regime_vol)))
        hi, lo = (
            max(o, px) * (1 + rng.random() * regime_vol),
            min(o, px) * (1 - rng.random() * regime_vol),
        )
        bars.append(Bar(t0 + i * STEP, o, hi, lo, px, rng.uniform(1e3, 1e5)))
    liq, d = [], 1e6
    for h in range(n * STEP // 3600 + 1):
        d *= 0.5 if h == 300 else rng.uniform(0.98, 1.02)  # one liquidity pull
        liq.append(LiquiditySample(t0 + h * 3600 - 7, d))
    return bars, liq


def test_tagger_produces_all_regimes_and_honors_history_minimum(cfg) -> None:  # type: ignore[no-untyped-def]
    bars, liq = _synthetic(1800, 1)
    tags = tag_series(bars, liq, cfg)
    assert all(t.regime is Regime.UNKNOWN for t in tags[: cfg.min_history_bars])
    seen = {t.raw for t in tags}
    assert {Regime.FREE_FALL, Regime.NERVOUS, Regime.CALM, Regime.RANGING} <= seen


def test_no_lookahead_every_bar(cfg) -> None:  # type: ignore[no-untyped-def]
    """For every bar i: scrambling bar i and everything after it, or deleting it,
    leaves tag i unchanged."""
    bars, liq = _synthetic(700, 3)
    full = tag_series(bars, liq, cfg)
    rng = random.Random(0)
    for i in range(0, len(bars), 7):
        t = bars[i].ts
        fut = [Bar(b.ts, *(b.close * rng.uniform(0.01, 100),) * 4, 0) for b in bars[i:]]
        fl = [s for s in liq if s.ts < t] + [LiquiditySample(t + k, rng.random()) for k in range(3)]
        assert tag_series(bars[:i] + fut, fl, cfg)[i] == full[i], i
        cut = [*bars[:i], replace(bars[i], open=1, high=1, low=1, close=1)]
        assert tag_series(cut, [s for s in liq if s.ts < t], cfg)[i] == full[i], i


def test_liquidity_pull_tags_free_fall_immediately(cfg) -> None:  # type: ignore[no-untyped-def]
    bars, liq = _synthetic(1800, 1)
    tags = tag_series(bars, liq, cfg)
    pull_ts = liq[300].ts
    after = [t for t in tags if pull_ts < t.ts <= pull_ts + 2 * 3600]
    assert after and all(t.regime is Regime.FREE_FALL for t in after)


def test_stale_liquidity_is_unknown(cfg) -> None:  # type: ignore[no-untyped-def]
    bars, liq = _synthetic(1800, 1)
    cut = bars[1500].ts - 3 * 3600
    tags = tag_series(bars, [s for s in liq if s.ts < cut], cfg)
    assert tags[1500].regime is Regime.UNKNOWN


def test_price_rule() -> None:
    from basebot.data.snapshot import PoolSnapshot
    from basebot.regimes.feed import FeedStatus, check_prices

    c = load_regime_config("config.yaml")
    now = datetime(2026, 11, 30, tzinfo=UTC)
    snap = PoolSnapshot.model_construct(  # type: ignore[call-arg]
        price_native_chain=1.0, price_native_dex=1.02
    )
    old = now - timedelta(minutes=31)
    assert check_prices(snap, now, now, now, c).status is FeedStatus.OK
    assert check_prices(snap, old, now, now, c).status is FeedStatus.BACKUP
    assert check_prices(snap, old, old, now, c).status is FeedStatus.PAUSE
    far = PoolSnapshot.model_construct(  # type: ignore[call-arg]
        price_native_chain=1.0, price_native_dex=1.031
    )
    assert check_prices(far, now, now, now, c).status is FeedStatus.PAUSE
    none = PoolSnapshot.model_construct(  # type: ignore[call-arg]
        price_native_chain=None, price_native_dex=None
    )
    assert check_prices(none, now, now, now, c).status is FeedStatus.PAUSE


def test_block_guess_handles_block_time_change() -> None:
    """Base went from 2 s to 0.2 s blocks; the time->block map must follow real anchors."""
    from basebot.regimes.liquidity import LiquidityHistory

    # blocks 0..1000 at 2 s, then 0.2 s
    def ts(b: int) -> int:
        return 2 * b if b <= 1000 else 2000 + (b - 1000) // 5

    known = [(b, ts(b)) for b in (0, 500, 1000, 3000, 6000)]
    assert LiquidityHistory._guess(known, 1000) == 500
    assert LiquidityHistory._guess(known, 2200) == 2000
    assert abs(ts(LiquidityHistory._guess(known, 2500)) - 2500) <= 1


def test_v3_depth_is_price_neutral_and_drops_on_a_pull() -> None:
    """balance0*sqrt(P) + balance1/sqrt(P): constant under a v2-style price move,
    and proportional to liquidity removed."""
    from basebot.constants import Q96
    from basebot.data.models import PoolInfo, PoolKind
    from basebot.data.rpc import Result, arg_word
    from basebot.regimes.liquidity import depth_value

    info = PoolInfo(
        pool="0x" + "1" * 40,
        kind=PoolKind.CONCENTRATED,
        token0="0x" + "2" * 40,
        token1="0x" + "3" * 40,
        decimals0=18,
        decimals1=18,
    )

    def depth(k: float, price: float) -> float:
        r0, r1 = math.sqrt(k / price), math.sqrt(k * price)  # x*y=k at price r1/r0
        parts = [
            Result(True, "0x" + arg_word(int(r0))),
            Result(True, "0x" + arg_word(int(r1))),
            Result(True, "0x" + arg_word(int(math.sqrt(price) * Q96))),
        ]
        v = depth_value(info, parts)
        assert v is not None
        return v

    base = depth(1e36, 1.0)
    assert depth(1e36, 0.1) == pytest.approx(base, rel=1e-6)  # 90% price crash: unchanged
    assert depth(1e36, 10.0) == pytest.approx(base, rel=1e-6)
    assert depth(0.49e36, 1.0) == pytest.approx(0.7 * base, rel=1e-6)  # half of k pulled
    assert depth_value(info, [Result(False, None)] * 3) is None
