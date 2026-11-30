"""The reflex: compact numeric state in, typed Decision out. Pure and fast.

Exit rules live in `check_exit`, which the live reflex, the label generator and
the backtest all call, so the three can never disagree about exits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from basebot.config import EntryConfig, ExitsConfig, Regime, StrategyConfig
from basebot.reflex.bars import Bar
from basebot.reflex.features import FEATURE_NAMES, is_complete
from basebot.reflex.model import CalibrationArtifact
from basebot.types import Action, Decision, ReasonCode

_PCT = 100
_I = {n: i for i, n in enumerate(FEATURE_NAMES)}


class ExitReason(StrEnum):
    STOP_LOSS = "stop_loss"
    TRAILING_STOP = "trailing_stop"
    TAKE_PROFIT = "take_profit"
    TIME_STOP = "time_stop"
    REGIME_EXIT = "regime_exit"


_EXIT_CODE = {
    ExitReason.STOP_LOSS: ReasonCode.STOP_LOSS,
    ExitReason.TRAILING_STOP: ReasonCode.TRAILING_STOP,
    ExitReason.TAKE_PROFIT: ReasonCode.TAKE_PROFIT,
    ExitReason.TIME_STOP: ReasonCode.TIME_STOP,
    ExitReason.REGIME_EXIT: ReasonCode.REGIME_EXIT,
}


@dataclass(frozen=True)
class PositionState:
    entry_price: float
    peak_price: float  # highest price seen since entry (before the current bar)
    bars_held: int
    value_usd: float


def check_exit(
    pos: PositionState, bar: Bar, regime: Regime, bar_closed: bool, cfg: ExitsConfig
) -> tuple[ExitReason, float] | None:
    """Exit reason and fill price, or None. Within a bar the stop is assumed to
    trigger first (pessimistic); gaps through a stop fill at the bar's open."""
    sl = pos.entry_price * (1 - cfg.stop_loss_pct / _PCT)
    if bar.low <= sl:
        return ExitReason.STOP_LOSS, min(sl, bar.open)
    armed = pos.peak_price >= pos.entry_price * (1 + cfg.trailing_arm_pct / _PCT)
    trail = pos.peak_price * (1 - cfg.trailing_stop_pct / _PCT)
    if armed and bar.low <= trail:
        return ExitReason.TRAILING_STOP, min(trail, bar.open)
    tp = pos.entry_price * (1 + cfg.take_profit_pct / _PCT)
    if bar.high >= tp:
        return ExitReason.TAKE_PROFIT, tp
    if bar_closed:
        if pos.bars_held + 1 >= cfg.max_hold_bars:
            return ExitReason.TIME_STOP, bar.close
        if regime in cfg.exit_regimes:
            return ExitReason.REGIME_EXIT, bar.close
    return None


def advance(pos: PositionState, bar: Bar) -> PositionState:
    """Bookkeeping after a closed bar with no exit: raise the peak, count the bar.
    Position value is marked separately by whoever owns the position."""
    return replace(pos, peak_price=max(pos.peak_price, bar.high), bars_held=pos.bars_held + 1)


def is_candidate(row: NDArray[np.float64], regime: Regime, cfg: EntryConfig) -> bool:
    if not is_complete(row) or regime not in cfg.regimes:
        return False
    return bool(
        row[_I["volume_ratio"]] >= cfg.min_volume_ratio
        and row[_I["ret_short_pct"]] >= cfg.min_ret_short_pct
        and row[_I["ret_long_pct"]] <= cfg.max_ret_long_pct
        and row[_I["drawdown_from_high_pct"]] <= cfg.max_drawdown_from_high_pct
    )


@dataclass(frozen=True)
class ReflexState:
    """Compact numeric snapshot for one token. Everything the reflex may look at."""

    token: str
    now: datetime
    features: NDArray[np.float64]  # one row, FEATURE_NAMES order
    regime: Regime
    bar: Bar  # latest price action (a closed bar, or a live tick as a flat bar)
    bar_closed: bool
    equity_usd: float
    position: PositionState | None


@dataclass(frozen=True)
class ReflexOutput:
    decision: Decision
    exit_reason: ExitReason | None = None
    exit_price_hint: float | None = None  # used by the backtest; live fills via quotes


class Reflex:
    def __init__(self, cfg: StrategyConfig, artifact: CalibrationArtifact | None) -> None:
        self.cfg = cfg
        self.artifact = artifact

    def calibration_problems(self, now: datetime) -> list[str]:
        if self.artifact is None:
            return ["no_calibration"]
        return self.artifact.validity(now, self.cfg)

    def decide(self, s: ReflexState) -> ReflexOutput:
        if s.position is not None:
            hit = check_exit(s.position, s.bar, s.regime, s.bar_closed, self.cfg.exits)
            if hit is not None:
                reason, px = hit
                d = Decision(
                    action=Action.SELL,
                    token=s.token,
                    size_usd=max(s.position.value_usd, 0.0),
                    confidence=0.0,
                    calibrated=False,  # exits do not need calibration
                    reason_code=_EXIT_CODE[reason],
                )
                return ReflexOutput(d, reason, px)
            return ReflexOutput(_hold())

        if not s.bar_closed or not is_candidate(s.features, s.regime, self.cfg.entry):
            return ReflexOutput(_hold())
        problems = self.calibration_problems(s.now)
        conf = 0.0
        if self.artifact is not None:
            conf = float(self.artifact.predict(s.features[None, :])[0])
        size = s.equity_usd * self.cfg.sizing.target_position_pct / _PCT
        if size <= 0:
            return ReflexOutput(_hold())
        d = Decision(
            action=Action.BUY,
            token=s.token,
            size_usd=size,
            confidence=min(max(conf, 0.0), 1.0),
            calibrated=not problems,
            reason_code=ReasonCode.MOMENTUM_ENTRY,
        )
        return ReflexOutput(d)


def _hold() -> Decision:
    return Decision(
        action=Action.HOLD,
        token=None,
        size_usd=0.0,
        confidence=0.0,
        calibrated=False,
        reason_code=ReasonCode.NO_SIGNAL,
    )
