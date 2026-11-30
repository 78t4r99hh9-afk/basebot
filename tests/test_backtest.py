"""Brake and backtest mechanics on small hand-made series."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import Any

from basebot.reflex.bars import Bar
from basebot.regimes.backtest import Costs, TokenData, simulate
from basebot.regimes.brake import BrakeConfig, BrakeState, check_entry
from basebot.regimes.strategies import Params
from basebot.regimes.tagger import LiquiditySample, Measures, Regime, Tag

T0 = int(datetime(2026, 9, 1, 12, tzinfo=UTC).timestamp())
CFG = BrakeConfig.load("config.yaml")


def test_brake_config_matches_owner_file() -> None:
    assert (
        CFG.max_drawdown_pct,
        CFG.max_daily_loss_pct,
        CFG.max_open_positions,
        CFG.max_orders_per_hour,
        CFG.max_data_age_bars,
    ) == (15, 3, 3, 6, 2)


def test_brake_blocks_each_rule() -> None:
    st = BrakeState(peak_equity=1000)
    st.on_mark(T0, 1000, CFG)
    ok: dict[str, Any] = dict(
        open_positions=0,
        has_stop=True,
        data_age_bars=0,
        token_passes_filter=True,
        entry_cost_pct=1.0,
    )
    assert check_entry(st, CFG, T0, **ok) == []
    assert check_entry(st, CFG, T0, **{**ok, "open_positions": 3})
    assert check_entry(st, CFG, T0, **{**ok, "has_stop": False})
    assert check_entry(st, CFG, T0, **{**ok, "data_age_bars": 3})
    assert check_entry(st, CFG, T0, **{**ok, "token_passes_filter": False})
    assert check_entry(st, CFG, T0, **{**ok, "entry_cost_pct": 1.6})
    st.order_times = [T0 - 60 * k for k in range(6)]
    assert any("order rate" in f for f in check_entry(st, CFG, T0, **ok))


def test_daily_cap_and_drawdown_latch() -> None:
    st = BrakeState(peak_equity=1000)
    st.on_mark(T0, 1000, CFG)
    assert st.on_mark(T0 + 900, 969, CFG) and st.daily_blocked
    st.on_mark(T0 + 86_400, 969, CFG)  # next Pacific day: daily cap resets
    assert not st.daily_blocked and st.halted is None
    st.on_mark(T0 + 86_400 + 900, 849, CFG)
    assert st.halted and "manual restart" in st.halted
    st.on_mark(T0 + 3 * 86_400, 2000, CFG)  # nothing un-halts it
    assert st.halted


def _token(closes: list[float], regime: Regime) -> TokenData:
    bars = [Bar(T0 + i * 900, c, c * 1.001, c * 0.999, c, 1e5) for i, c in enumerate(closes)]
    m = Measures(2000, 1.0, 30.0, 0.0, 0.2, 1.0, 0.0, ())
    tags = [Tag(b.ts, regime, regime, m, "test", "unchanged") for b in bars]
    liq = [LiquiditySample(T0 - 3600 + h * 3600, 1e9) for h in range(len(bars) // 4 + 2)]
    return TokenData("TST", bars, tags, 30.0, 1e7, liq, True)


def test_calm_breakout_then_stop_fills_at_gap_open_with_costs() -> None:
    closes = [1.0] * 30 + [1.05, 1.06] + [0.80] * 5  # breakout, then a gap down through the stop
    t = _token(closes, Regime.CALM)
    t.bars[32] = dataclasses.replace(t.bars[32], open=0.80, high=0.80, low=0.79, close=0.80)
    r = simulate(
        [t], Params.load("config.yaml"), Costs(70, 0.1), CFG, T0, t.bars[-1].ts + 900, 1000.0
    )
    assert len(r.trades) == 1
    tr = r.trades[0]
    assert tr.strategy == "CALM" and tr.why_out == "stop hit"
    assert tr.exit_px == 0.80  # gapped below the stop: filled at the (worse) open
    assert tr.cost_usd > 0 and tr.pnl_usd < 0
    risk = 1000 * CFG.risk_per_trade_pct / 100
    assert -tr.pnl_usd > risk  # a gap can lose more than planned; that is reported, not hidden


def test_no_entries_in_free_fall() -> None:
    closes = [1.0] * 30 + [1.05, 1.06, 1.07, 1.08]
    r = simulate(
        [_token(closes, Regime.FREE_FALL)],
        Params.load("config.yaml"),
        Costs(70, 0.1),
        CFG,
        T0,
        T0 + len(closes) * 900,
        1000.0,
    )
    assert r.trades == []
