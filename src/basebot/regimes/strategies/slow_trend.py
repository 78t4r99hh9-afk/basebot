"""SLOW_TREND (experiment, pre-registered in research/plans/2026-11-30-slow-trend.yaml).
Not traded. Never active unless it passes every gate and the owner approves.

Plain English:
  ENTRY  The last closed bar is above its N-day average, that average is higher than it
         was 1 day earlier, and the regime is not FREE_FALL (or UNKNOWN).
  EXIT   A bar closes below the N-day average (sell at next open); OR the regime turns
         FREE_FALL (sell at next open); OR 14 days pass; OR the stop is hit.
  STOP   3 x daily volatility below entry (volatility of daily returns over 14 days).
  SIZE   0.5% risk like everything else; the brake and position caps are unchanged.
"""

from __future__ import annotations

import itertools
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from basebot.constants import HOURS_PER_DAY, SECONDS_PER_MINUTE
from basebot.regimes.backtest import TokenData
from basebot.regimes.strategies import Plan
from basebot.regimes.tagger import Regime

NAME = "SLOW_TREND"


@dataclass(frozen=True)
class SlowConfig:
    avg_days_grid: list[int]
    slope_lookback_days: int
    stop_vol_mult: float
    vol_days: int
    max_hold_days: int
    min_trades: int

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> SlowConfig:
        e = yaml.safe_load(Path(path).read_text())["experiments"]["slow_trend"]
        return cls(
            [int(x) for x in e["avg_days_grid"]],
            int(e["slope_lookback_days"]),
            float(e["stop_vol_mult"]),
            int(e["vol_days"]),
            int(e["max_hold_days"]),
            int(e["min_trades"]),
        )


def planner(
    cfg: SlowConfig, avg_days: int, bar_minutes: int
) -> Callable[[TokenData, int], Plan | None]:
    per_day = HOURS_PER_DAY * SECONDS_PER_MINUTE // bar_minutes  # bars per day
    n, lag = avg_days * per_day, cfg.slope_lookback_days * per_day
    need = max(n + lag, cfg.vol_days * per_day) + 1

    def plan(t: TokenData, i: int) -> Plan | None:
        if i < need or t.tags[i].regime in (Regime.FREE_FALL, Regime.UNKNOWN):
            return None
        last = t.bars[i - 1].close
        avg_now, avg_before = t.avg_close(i, n), t.avg_close(i - lag, n)
        if not (last > avg_now > avg_before):
            return None
        daily = [t.bars[i - 1 - k * per_day].close for k in range(cfg.vol_days + 1)]
        rets = [a / b - 1 for a, b in itertools.pairwise(daily) if b > 0]
        if len(rets) < cfg.vol_days:
            return None
        vol = statistics.stdev(rets)
        stop = last * (1 - cfg.stop_vol_mult * vol)
        if stop <= 0 or vol <= 0:
            return None
        return Plan(
            strategy=NAME,
            atr=last * vol,
            stop=stop,
            risk_mult=1.0,
            max_hold_bars=cfg.max_hold_days * per_day,
            exit_below_avg_bars=n,
            reason=f"above rising {avg_days}-day average (daily vol {vol * 100:.1f}%)",
        )

    return plan
