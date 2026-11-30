"""Forward test slow_trend_daily: settings match the committed plan; daily-only mechanics."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import yaml

from basebot.reflex.bars import Bar
from basebot.regimes.backtest import Costs, TokenData, simulate
from basebot.regimes.brake import BrakeConfig
from basebot.regimes.strategies import Params
from basebot.regimes.strategies.slow_trend_daily import NAME, DailyConfig, planner
from basebot.regimes.tagger import LiquiditySample, Measures, Regime, Tag

PLAN = Path("research/plans/2026-12-01-forward-slow-trend-daily.yaml")
STEP = 900
T0 = int(datetime(2026, 9, 1, tzinfo=UTC).timestamp())


def test_config_matches_preregistered_plan() -> None:
    dc = DailyConfig.load("config.yaml")
    plan = yaml.safe_load(PLAN.read_text())
    assert dc.start_ts == int(datetime(2026, 12, 1, tzinfo=UTC).timestamp())
    assert plan["start"] == "2026-12-01T00:00:00Z" and plan["days"] == dc.days == 60
    text = yaml.safe_dump(plan)
    for phrase in (
        "last 7 daily closes",
        "3 x daily volatility",
        "14 daily returns",
        "14 days pass",
        "at least 10 trades",
    ):
        assert phrase in text.replace("\n", " ").replace("  ", " "), phrase
    assert (dc.avg_days, dc.stop_vol_mult, dc.vol_days, dc.max_hold_days, dc.min_trades) == (
        7,
        3.0,
        14,
        14,
        10,
    )
    assert str(dc.universe_file) == plan["universe_file"]


def _token(n_days: int, daily_moves: list[float]) -> TokenData:
    bars, px = [], 1.0
    for i in range(n_days * 96):
        day = i // 96
        move = daily_moves[day % len(daily_moves)]
        o = px
        px = px * math.exp(move / 96 + (0.002 if i % 2 else -0.002))
        bars.append(Bar(T0 + i * STEP, o, max(o, px) * 1.001, min(o, px) * 0.999, px, 1e5))
    m = Measures(5000, 1.0, 40.0, 0.0, 0.0, 1.0, 0.0, ())
    tags = [Tag(b.ts, Regime.RANGING, Regime.RANGING, m, "t", "unchanged") for b in bars]
    liq = [LiquiditySample(T0 - 3600 + h * 3600, 1e9) for h in range(n_days * 24 + 2)]
    return TokenData("TST", bars, tags, 30.0, 1e7, liq, True)


def test_decides_only_at_utc_midnight_and_exits_on_daily_close() -> None:
    dc = DailyConfig.load("config.yaml")
    t = _token(60, [0.05] * 25 + [-0.08] * 10 + [0.04] * 25)  # up, down, up
    fn = planner(dc, STEP)
    fired = [i for i in range(len(t.bars)) if fn(t, i) is not None]
    assert fired and all(t.bars[i].ts % 86_400 == 0 for i in fired)
    r = simulate(
        [t],
        Params.load("config.yaml"),
        Costs(70, 0.1),
        BrakeConfig.load("config.yaml"),
        T0,
        t.bars[-1].ts + STEP,
        1000.0,
        frozenset({NAME}),
        fn,
    )
    assert r.trades
    for tr in r.trades:
        assert tr.entry_ts % 86_400 == 0  # entered at the open right after a UTC day closed
        if tr.why_out == "daily close below its average":
            assert tr.exit_ts % 86_400 == 0  # sold at the next open after the daily close
        assert tr.why_out != "closed below its average"  # no 15-minute average exits
    # holds last days, not hours, on a clean trend
    assert max(tr.exit_ts - tr.entry_ts for tr in r.trades) >= 5 * 86_400
