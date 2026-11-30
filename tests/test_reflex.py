from __future__ import annotations

import itertools
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from basebot.config import (
    ConfigError,
    Regime,
    load_execution_config,
    load_risk_config,
    load_strategy_config,
    parse_strategy_config,
)
from basebot.reflex.bars import Bar, BarBuilder, normalize
from basebot.reflex.features import FEATURE_NAMES, compute_features
from basebot.reflex.model import (
    CalibrationArtifact,
    auc,
    brier,
    ece,
    fit_isotonic,
    fit_logistic,
    isotonic_predict,
)
from basebot.reflex.regime import classify
from basebot.reflex.strategy import (
    ExitReason,
    PositionState,
    Reflex,
    ReflexState,
    advance,
    check_exit,
)
from basebot.research import backtest as bt
from basebot.research.costs import cost_bps_per_side, net_return
from basebot.research.dataset import Samples, prepare, simulate_trade, time_split
from basebot.research.fit import fit
from basebot.research.history import PoolHistory
from basebot.types import Action, ReasonCode
from tests.conftest import REPO

STRAT = load_strategy_config(REPO / "config/strategy.yaml")
RISK = load_risk_config(REPO / "config/risk.yaml")
EX = load_execution_config(REPO / "config/execution.yaml")
STEP = STRAT.bars.timeframe_minutes * 60
T0 = 1_796_000_000 - 1_796_000_000 % STEP
NOW = datetime.fromtimestamp(T0, UTC)
_I = {n: i for i, n in enumerate(FEATURE_NAMES)}


def flat_bars(n: int, price: float = 1.0, vol: float = 100.0) -> list[Bar]:
    return [Bar(T0 + i * STEP, price, price, price, price, vol) for i in range(n)]


def walk(n: int, seed: int, drift: float = 0.0, sigma: float = 0.01) -> list[Bar]:
    rng = np.random.default_rng(seed)
    px, out = 1.0, []
    for i in range(n):
        o = px
        px *= math.exp(drift + sigma * rng.standard_normal())
        hi, lo = max(o, px) * (1 + sigma / 4), min(o, px) * (1 - sigma / 4)
        out.append(Bar(T0 + i * STEP, o, hi, lo, px, float(100 + rng.integers(0, 50))))
    return out


# ---- config ------------------------------------------------------------------------


def test_strategy_config_guards() -> None:
    raw = yaml.safe_load((REPO / "config/strategy.yaml").read_text())
    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["calibration"]["embargo_bars"] = bad["exits"]["max_hold_bars"] - 1
    with pytest.raises(ConfigError, match="embargo"):
        parse_strategy_config(yaml.safe_dump(bad))
    bad2 = yaml.safe_load(yaml.safe_dump(raw))
    bad2["features"]["ema_fast_bars"] = bad2["features"]["ema_slow_bars"]
    with pytest.raises(ConfigError, match="ema_fast"):
        parse_strategy_config(yaml.safe_dump(bad2))


def test_fingerprint_tracks_signal_config_only() -> None:
    raw = yaml.safe_load((REPO / "config/strategy.yaml").read_text())
    base = parse_strategy_config(yaml.safe_dump(raw)).fingerprint()
    raw["research"]["history_pages"] += 1
    assert parse_strategy_config(yaml.safe_dump(raw)).fingerprint() == base
    raw["exits"]["take_profit_pct"] += 1
    assert parse_strategy_config(yaml.safe_dump(raw)).fingerprint() != base


# ---- bars -----------------------------------------------------------------------------


def test_normalize_fills_gaps_and_drops_bad_bars() -> None:
    bars = [
        Bar(T0, 1, 1, 1, 1, 5),
        Bar(T0 + 3 * STEP, 2, 2, 2, 2, 5),
        Bar(T0 + 3 * STEP, 9, 9, 9, 9, 9),  # duplicate ts: last wins
        Bar(T0 + 4 * STEP, 1, 0.5, 1, 1, 1),  # high < open: invalid
        Bar(T0 + 5 * STEP + 7, 1, 1, 1, 1, 1),  # misaligned
    ]
    out = normalize(bars, STEP)
    assert [b.ts for b in out] == [T0 + i * STEP for i in range(4)]
    assert out[1] == Bar(T0 + STEP, 1, 1, 1, 1, 0.0)  # flat fill at previous close
    assert out[3].close == 9


def test_bar_builder_from_ticks() -> None:
    b = BarBuilder(STEP)
    b.seed(flat_bars(2))
    assert b.add(T0 + 2 * STEP + 10, 1.1, 50) is None
    assert b.add(T0 + 2 * STEP + 100, 0.9, 80) is None
    closed = b.add(T0 + 3 * STEP + 1, 1.0, 20)
    assert closed == Bar(T0 + 2 * STEP, 1.0, 1.1, 0.9, 0.9, 80)
    assert b.add(T0 + 2 * STEP + 200, 5.0, 1) is None  # late sample for a closed bar
    assert b.bars[-1] == closed and b.last_price() == 1.0


# ---- features and regime -------------------------------------------------------------


def test_features_flat_series() -> None:
    f = compute_features(flat_bars(STRAT.features.min_history_bars + 5), STRAT.features)
    row = f[-1]
    assert np.all(np.isfinite(row))
    for name in ("ret_short_pct", "ret_long_pct", "ema_gap_pct", "vol_pct", "efficiency"):
        assert row[_I[name]] == pytest.approx(0, abs=1e-12)
    assert row[_I["volume_ratio"]] == pytest.approx(1)
    assert np.all(np.isnan(f[: STRAT.features.min_history_bars - 1]))
    assert classify(row, STRAT.regime) is Regime.CHOP


def test_features_trend_and_regimes() -> None:
    n = STRAT.features.min_history_bars + 20
    up = [
        Bar(T0 + i * STEP, 1.002**i, 1.002 ** (i + 1), 1.002**i, 1.002 ** (i + 1), 100)
        for i in range(n)
    ]
    row = compute_features(up, STRAT.features)[-1]
    assert row[_I["efficiency"]] == pytest.approx(1, abs=1e-9)
    assert classify(row, STRAT.regime) is Regime.TREND_UP
    down = [Bar(b.ts, 1 / b.open, 1 / b.low, 1 / b.high, 1 / b.close, 100) for b in up]
    assert classify(compute_features(down, STRAT.features)[-1], STRAT.regime) is Regime.TREND_DOWN
    wild = walk(n, 1, sigma=0.08)
    assert classify(compute_features(wild, STRAT.features)[-1], STRAT.regime) is Regime.HIGH_VOL
    assert classify(compute_features(up[:10], STRAT.features)[-1], STRAT.regime) is Regime.UNKNOWN


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 60))
def test_features_have_no_lookahead(seed: int, extra: int) -> None:
    n = STRAT.features.min_history_bars + 30
    bars = walk(n + extra, seed)
    a = compute_features(bars[:n], STRAT.features)
    b = compute_features(bars, STRAT.features)
    np.testing.assert_allclose(a, b[:n], equal_nan=True, rtol=1e-12, atol=1e-12)


# ---- exits ----------------------------------------------------------------------------


E = STRAT.exits


def pos(entry: float = 1.0, peak: float = 1.0, held: int = 0) -> PositionState:
    return PositionState(entry, peak, held, 100.0)


def test_stop_beats_take_profit_in_the_same_bar() -> None:
    bar = Bar(T0, 1.0, 1.2, 0.9, 1.0, 1)
    hit = check_exit(pos(), bar, Regime.TREND_UP, True, E)
    assert hit is not None and hit[0] is ExitReason.STOP_LOSS
    assert hit[1] == pytest.approx(1 - E.stop_loss_pct / 100)


def test_gap_through_stop_fills_at_open() -> None:
    bar = Bar(T0, 0.8, 0.85, 0.7, 0.8, 1)
    assert check_exit(pos(), bar, Regime.CHOP, False, E) == (ExitReason.STOP_LOSS, 0.8)


def test_trailing_only_after_arming() -> None:
    near = 1 + (E.trailing_arm_pct - 0.5) / 100
    armed = 1 + (E.trailing_arm_pct + 2) / 100
    drop = armed * (1 - E.trailing_stop_pct / 100) * 0.999
    bar = Bar(T0, armed, armed, drop, drop, 1)
    assert (
        check_exit(pos(peak=near), Bar(T0, near, near, 0.97, 0.97, 1), Regime.CHOP, False, E)
        is None
    )
    hit = check_exit(pos(peak=armed), bar, Regime.CHOP, False, E)
    assert hit is not None and hit[0] is ExitReason.TRAILING_STOP


def _reason(hit: tuple[ExitReason, float] | None) -> ExitReason | None:
    return None if hit is None else hit[0]


def test_take_profit_time_and_regime_exits() -> None:
    tp = 1 + E.take_profit_pct / 100
    hit = check_exit(pos(), Bar(T0, 1, tp, 1, 1, 1), Regime.CHOP, False, E)
    assert hit is not None and hit[0] is ExitReason.TAKE_PROFIT and hit[1] == pytest.approx(tp)
    quiet = Bar(T0, 1, 1, 1, 1, 1)
    old = pos(held=E.max_hold_bars - 1)
    assert _reason(check_exit(old, quiet, Regime.CHOP, True, E)) is ExitReason.TIME_STOP
    assert check_exit(old, quiet, Regime.CHOP, False, E) is None
    assert _reason(check_exit(pos(), quiet, Regime.TREND_DOWN, True, E)) is ExitReason.REGIME_EXIT
    assert check_exit(pos(), quiet, Regime.TREND_DOWN, False, E) is None  # only at bar close


def test_advance_raises_peak() -> None:
    p = advance(pos(), Bar(T0, 1, 1.05, 0.99, 1.02, 1))
    assert p.peak_price == 1.05 and p.bars_held == 1


# ---- model and calibration ------------------------------------------------------------


def test_logistic_recovers_signal() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5000, 2))
    y = (rng.random(5000) < 1 / (1 + np.exp(-(2 * x[:, 0] - 1)))).astype(float)
    w, b = fit_logistic(x, y, 0.0, 25)
    assert (
        w[0] == pytest.approx(2, abs=0.2) and abs(w[1]) < 0.2 and b == pytest.approx(-1, abs=0.15)
    )


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 50))
def test_isotonic_monotone_with_min_blocks(seed: int, min_block: int) -> None:
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(400)
    y = (rng.random(400) < 1 / (1 + np.exp(-s))).astype(float)
    bounds, probs = fit_isotonic(s, y, min_block)
    assert all(a < b for a, b in itertools.pairwise(probs))
    assert all(0 <= p <= 1 for p in probs)
    p = isotonic_predict(np.sort(rng.standard_normal(100)), bounds, probs)
    assert np.all(np.diff(p) >= 0)
    counts = np.diff(np.searchsorted(np.sort(s), bounds, side="right"), prepend=0)
    assert counts.min() >= min(min_block, 400) or len(probs) == 1


def test_metrics() -> None:
    y = np.array([0.0, 0, 1, 1])
    assert brier(np.array([0.0, 0, 1, 1]), y) == 0
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1
    assert ece(np.array([0.5, 0.5, 0.5, 0.5]), y, 10) == pytest.approx(0)


def _synthetic_samples(n: int, signal: float, seed: int) -> Samples:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, len(FEATURE_NAMES)))
    z = signal * x[:, 0] - 0.3
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    ts = T0 + np.arange(n, dtype=np.int64) * STEP
    return Samples(ts, ts + STEP, np.zeros(n, dtype=np.int64), x, y, np.where(y > 0, 0.05, -0.04))


def test_fit_finds_planted_signal_and_is_valid() -> None:
    art = fit(_synthetic_samples(6000, 3.0, 1), 1, STRAT, RISK)
    assert art.test.ece < STRAT.calibration.max_ece
    assert art.test.n_above_floor > 0
    assert art.test.win_rate_above_floor is not None and art.test.win_rate_above_floor >= 0.6
    assert art.validity(art.created_at, STRAT) == []


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_no_signal_never_reaches_the_floor(seed: int) -> None:
    """Key safety property: noise must not be calibrated into confidence."""
    art = fit(_synthetic_samples(6000, 0.0, seed), 1, STRAT, RISK)
    assert art.test.n_above_floor == 0
    assert max(art.iso_probs) < RISK.min_confidence


def test_time_split_purges_and_embargoes() -> None:
    s = _synthetic_samples(3000, 1.0, 5)
    s = Samples(s.ts, s.ts + 40 * STEP, s.pool, s.x, s.y, s.net_ret)
    sp = time_split(s, STRAT)
    gap = STRAT.calibration.embargo_bars * STEP
    assert np.all(s.exit_ts[sp.train] < sp.t1)
    assert np.all(s.ts[sp.calibrate] >= sp.t1 + gap) and np.all(s.exit_ts[sp.calibrate] < sp.t2)
    assert np.all(s.ts[sp.test] >= sp.t2 + gap)
    assert not np.any(sp.train & sp.calibrate) and not np.any(sp.calibrate & sp.test)


def test_artifact_validity_and_roundtrip(tmp_path: Path) -> None:
    art = fit(_synthetic_samples(6000, 3.0, 1), 1, STRAT, RISK)
    path = tmp_path / "cal.json"
    art.save(path)
    again = CalibrationArtifact.load(path)
    assert again is not None and again.iso_probs == art.iso_probs
    late = art.created_at + timedelta(days=STRAT.calibration.max_age_days + 1)
    assert "calibration_expired" in art.validity(late, STRAT)
    changed = STRAT.model_copy(
        update={"exits": STRAT.exits.model_copy(update={"max_hold_bars": 47})}
    )
    assert "strategy_config_changed" in art.validity(art.created_at, changed)
    assert CalibrationArtifact.load(tmp_path / "missing.json") is None


# ---- reflex decisions -------------------------------------------------------------------


def _row(**over: float) -> np.ndarray:  # type: ignore[type-arg,unused-ignore]
    r = np.array([1.0, 2.0, 2.0, 0.1, 1.0, 2.0, 0.5, 1.0])
    for k, v in over.items():
        r[_I[k]] = v
    return r


def test_reflex_entry_requires_valid_calibration() -> None:
    art = fit(_synthetic_samples(6000, 3.0, 1), 1, STRAT, RISK)
    st_ = ReflexState(
        "0x" + "9" * 40,
        art.created_at,
        _row(),
        Regime.TREND_UP,
        Bar(T0, 1, 1, 1, 1, 1),
        True,
        10_000.0,
        None,
    )
    d = Reflex(STRAT, art).decide(st_).decision
    assert d.action is Action.BUY and d.calibrated
    assert d.size_usd == pytest.approx(10_000 * STRAT.sizing.target_position_pct / 100)
    no_art = Reflex(STRAT, None).decide(st_).decision
    assert no_art.action is Action.BUY and not no_art.calibrated and no_art.confidence == 0
    late = (
        Reflex(STRAT, art)
        .decide(ReflexState(st_.token, art.created_at + timedelta(days=30), *_rest(st_)))
        .decision
    )
    assert not late.calibrated


def _rest(s: ReflexState) -> tuple:  # type: ignore[type-arg]
    return (s.features, s.regime, s.bar, s.bar_closed, s.equity_usd, s.position)


def test_reflex_holds_outside_candidates_and_exits_positions() -> None:
    r = Reflex(STRAT, None)
    tok = "0x" + "9" * 40
    bar = Bar(T0, 1, 1, 1, 1, 1)
    for row, regime in (
        (_row(), Regime.CHOP),
        (_row(volume_ratio=0.1), Regime.TREND_UP),
        (_row(ret_long_pct=99.0), Regime.TREND_UP),
    ):
        assert r.decide(
            ReflexState(tok, NOW, row, regime, bar, True, 1e4, None)
        ).decision.action is (Action.HOLD)
    assert r.decide(
        ReflexState(tok, NOW, _row(), Regime.TREND_UP, bar, False, 1e4, None)
    ).decision.action is (Action.HOLD)  # entries only at bar close
    crash = Bar(T0, 1, 1, 0.5, 0.5, 1)
    out = r.decide(ReflexState(tok, NOW, _row(), Regime.CHOP, crash, False, 1e4, pos()))
    assert out.decision.action is Action.SELL and out.decision.reason_code is ReasonCode.STOP_LOSS
    assert out.decision.size_usd == 100.0 and out.exit_reason is ExitReason.STOP_LOSS


# ---- costs, labels, backtest -------------------------------------------------------------


def test_costs_and_net_return() -> None:
    c = cost_bps_per_side(30, 1_000_000, 100, EX)
    assert c == pytest.approx(30 + 2 + 70 + 10)
    assert net_return(1.0, 1.0, c) < 0
    assert net_return(1.0, 1.1, 0) == pytest.approx(0.1)


def test_simulate_trade_take_profit_and_unfinished() -> None:
    bars = flat_bars(5)
    tp = 1 + E.take_profit_pct / 100
    bars[3] = Bar(bars[3].ts, 1, tp * 1.01, 1, tp, 1)
    regimes = [Regime.TREND_UP] * 5
    tr = simulate_trade(bars, regimes, 1, E, 0.0)
    assert tr is not None and tr.reason is ExitReason.TAKE_PROFIT and tr.exit_idx == 3
    assert tr.net_ret == pytest.approx(E.take_profit_pct / 100)
    assert simulate_trade(flat_bars(5), regimes, 1, E, 0.0) is None  # never closes


def _history(bars: list[Bar], token: str) -> PoolHistory:
    return PoolHistory(
        pool=token,
        token=token,
        quote_token="0x" + "4" * 40,
        symbol=token[-4:],
        factory=None,
        kind="v2_volatile",
        fee_bps=30.0,
        liquidity_usd=5_000_000.0,
        fetched_at=NOW,
        bars=[(b.ts, b.open, b.high, b.low, b.close, b.volume_usd) for b in bars],
    )


# Synthetic walks rarely clear the live entry filter; these tests are about the
# portfolio mechanics, so they loosen the filter (and fit the artifact to that config).
LOOSE = STRAT.model_copy(
    update={
        "entry": STRAT.entry.model_copy(
            update={"regimes": frozenset(Regime) - {Regime.UNKNOWN}, "min_volume_ratio": 0.0}
        )
    }
)


def _always_confident(created: datetime) -> CalibrationArtifact:
    art = fit(_synthetic_samples(6000, 3.0, 1), 1, LOOSE, RISK)
    return art.model_copy(
        update={"iso_bounds": [float("inf")], "iso_probs": [0.95], "created_at": created}
    )


def _pools(k: int) -> list:  # type: ignore[type-arg]
    return [
        prepare(_history(walk(1200, s, drift=0.001, sigma=0.006), f"0x{s:040x}"), LOOSE, EX)
        for s in range(1, k + 1)
    ]


def test_backtest_respects_risk_caps_and_conserves_cash() -> None:
    pools = _pools(6)
    start = T0 + STRAT.features.min_history_bars * STEP
    art = _always_confident(datetime.fromtimestamp(start, UTC))
    res = bt.run(pools, LOOSE, RISK, art, start, bt.Mode.MODEL)
    assert res.trades, "loose entry filter + full confidence must produce entries"
    assert "max_open_positions" in res.rejections  # the cap actually bound
    # never more than max_open_positions at once (exits free the slot at bar ts)
    events = sorted([(t.entry_ts, 1) for t in res.trades] + [(t.exit_ts, -1) for t in res.trades])
    live = peak = 0
    for _, d in events:
        live += d
        peak = max(peak, live)
    assert peak <= RISK.max_open_positions
    cap = max(e for _, e in res.equity) * RISK.max_position_pct / 100  # % of current equity
    assert all(t.size_usd <= cap + 1e-9 for t in res.trades)
    # cash identity: start + realized pnl - cost of still-open positions
    expected = RISK.starting_equity_paper + sum(t.pnl_usd for t in res.trades) - res.open_cost_usd
    assert res.cash_end == pytest.approx(expected)


def test_backtest_uncalibrated_never_trades() -> None:
    pools = _pools(3)
    start = T0 + STRAT.features.min_history_bars * STEP
    res = bt.run(pools, LOOSE, RISK, None, start, bt.Mode.MODEL)
    assert not res.trades and res.entries_proposed > 0
    assert set(res.rejections) == {"uncalibrated_confidence"}
    base = bt.run(pools, LOOSE, RISK, None, start, bt.Mode.ALL_CANDIDATES)
    assert base.trades  # same data, confidence forced: entries happen


def test_validity_gates_on_test_quality() -> None:
    art = fit(_synthetic_samples(6000, 3.0, 1), 1, STRAT, RISK)
    assert art.validity(art.created_at, STRAT) == []
    bad_ece = art.model_copy(
        update={"test": art.test.model_copy(update={"ece": STRAT.calibration.max_ece + 0.01})}
    )
    assert "test_ece_too_high" in bad_ece.validity(art.created_at, STRAT)
    nan_ece = art.model_copy(update={"test": art.test.model_copy(update={"ece": float("nan")})})
    assert "test_ece_too_high" in nan_ece.validity(art.created_at, STRAT)
    few = art.model_copy(
        update={"test": art.test.model_copy(update={"n": STRAT.calibration.min_test_samples - 1})}
    )
    assert "too_few_test_samples" in few.validity(art.created_at, STRAT)
    # and the reflex turns any invalidity into calibrated=False
    st_ = ReflexState(
        "0x" + "9" * 40,
        art.created_at,
        _row(),
        Regime.TREND_UP,
        Bar(T0, 1, 1, 1, 1, 1),
        True,
        10_000.0,
        None,
    )
    for a in (bad_ece, nan_ece, few):
        assert not Reflex(STRAT, a).decide(st_).decision.calibrated


def test_fingerprint_is_stable_across_processes() -> None:
    """Regression: sets were serialized in hash order, which Python randomizes per
    process, so a restart could silently invalidate a good calibration."""
    import os
    import subprocess
    import sys

    code = (
        "from basebot.config import load_strategy_config;"
        f"print(load_strategy_config({str(REPO / 'config/strategy.yaml')!r}).fingerprint())"
    )
    seen = set()
    for seed in ("0", "1", "2", "12345"):
        env = os.environ | {"PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
        )
        seen.add(out.stdout.strip())
    assert seen == {STRAT.fingerprint()}


def test_auc_handles_ties() -> None:
    """Regression: tied scores were ranked arbitrarily, so constant predictions gave 0."""
    y = np.array([1.0, 1, 0, 0, 0])
    assert auc(np.full(5, 0.3), y) == pytest.approx(0.5)
    assert auc(np.array([0.9, 0.5, 0.5, 0.1, 0.1]), y) == pytest.approx(5.5 / 6)
