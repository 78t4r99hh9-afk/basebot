"""Labeled samples from history: every entry candidate, labeled by simulating the
reflex's own exit rules on the bars that follow, net of costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from basebot.config import ExecutionConfig, ExitsConfig, Regime, StrategyConfig
from basebot.reflex.bars import Bar, step_seconds
from basebot.reflex.features import compute_features
from basebot.reflex.regime import classify_all
from basebot.reflex.strategy import ExitReason, PositionState, advance, check_exit, is_candidate
from basebot.research.costs import cost_bps_per_side, net_return
from basebot.research.history import PoolHistory


@dataclass(frozen=True)
class TradeResult:
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    reason: ExitReason
    net_ret: float


def simulate_trade(
    bars: list[Bar], regimes: list[Regime], signal_idx: int, exits: ExitsConfig, cost_bps: float
) -> TradeResult | None:
    """Enter at the open of the bar after the signal; walk bars through check_exit.
    None if the data ends before the trade closes."""
    e = signal_idx + 1
    if e >= len(bars):
        return None
    entry = bars[e].open
    pos = PositionState(entry_price=entry, peak_price=entry, bars_held=0, value_usd=0.0)
    for j in range(e, len(bars)):
        hit = check_exit(pos, bars[j], regimes[j], True, exits)
        if hit is not None:
            reason, px = hit
            return TradeResult(e, j, entry, px, reason, net_return(entry, px, cost_bps))
        pos = advance(pos, bars[j])
    return None


@dataclass
class Prepared:
    """One pool's bars with features and regimes for the full history."""

    hist: PoolHistory
    bars: list[Bar]
    feats: NDArray[np.float64]
    regimes: list[Regime]
    cost_bps: float


def prepare(hist: PoolHistory, strat: StrategyConfig, ex: ExecutionConfig) -> Prepared:
    bars = hist.as_bars(step_seconds(strat.bars.timeframe_minutes))
    feats = compute_features(bars, strat.features)
    regimes = classify_all(feats, strat.regime)
    cost = cost_bps_per_side(
        hist.fee_bps, hist.liquidity_usd, strat.backtest.size_usd, ex, hist.measured_roundtrip_bps
    )
    return Prepared(hist, bars, feats, regimes, cost)


@dataclass
class Samples:
    ts: NDArray[np.int64]  # signal bar open time
    exit_ts: NDArray[np.int64]
    pool: NDArray[np.int64]
    x: NDArray[np.float64]  # full FEATURE_NAMES rows
    y: NDArray[np.float64]  # 1 if net return > 0
    net_ret: NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.ts)

    def take(self, m: NDArray[np.bool_]) -> Samples:
        return Samples(
            self.ts[m], self.exit_ts[m], self.pool[m], self.x[m], self.y[m], self.net_ret[m]
        )


def build_samples(prepared: list[Prepared], strat: StrategyConfig) -> Samples:
    ts, ets, pool, xs, ys, rets = [], [], [], [], [], []
    for k, p in enumerate(prepared):
        for i in range(len(p.bars)):
            if not is_candidate(p.feats[i], p.regimes[i], strat.entry):
                continue
            tr = simulate_trade(p.bars, p.regimes, i, strat.exits, p.cost_bps)
            if tr is None:
                continue
            ts.append(p.bars[i].ts)
            ets.append(p.bars[tr.exit_idx].ts)
            pool.append(k)
            xs.append(p.feats[i])
            ys.append(1.0 if tr.net_ret > 0 else 0.0)
            rets.append(tr.net_ret)
    n_feat = prepared[0].feats.shape[1] if prepared else 0
    return Samples(
        np.asarray(ts, dtype=np.int64),
        np.asarray(ets, dtype=np.int64),
        np.asarray(pool, dtype=np.int64),
        np.asarray(xs, dtype=np.float64).reshape(-1, n_feat),
        np.asarray(ys, dtype=np.float64),
        np.asarray(rets, dtype=np.float64),
    )


@dataclass(frozen=True)
class Split:
    train: NDArray[np.bool_]
    calibrate: NDArray[np.bool_]
    test: NDArray[np.bool_]
    t1: int
    t2: int


def time_split(s: Samples, strat: StrategyConfig) -> Split:
    """Train | calibrate | test by signal time. A sample only belongs to a split
    if its whole label horizon (signal -> exit) lies inside it, and each later
    split starts an embargo after the previous boundary."""
    c = strat.calibration
    if not len(s):
        empty = np.zeros(0, dtype=bool)
        return Split(empty, empty, empty, 0, 0)
    lo, hi = int(s.ts.min()), int(s.ts.max())
    t1 = lo + int((hi - lo) * c.train_frac)
    t2 = lo + int((hi - lo) * (c.train_frac + c.calibrate_frac))
    gap = c.embargo_bars * step_seconds(strat.bars.timeframe_minutes)
    train = s.exit_ts < t1
    cal = (s.ts >= t1 + gap) & (s.exit_ts < t2)
    test = s.ts >= t2 + gap
    return Split(train, cal, test, t1, t2)
