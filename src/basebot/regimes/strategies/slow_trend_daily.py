"""SLOW_TREND_DAILY (FORWARD TEST ONLY, no money). Pre-registered in
research/plans/2026-12-01-forward-slow-trend-daily.yaml; judged only on data from its start.

Plain English:
  WHEN   Once a day at 00:00 UTC, looking at the UTC day that just closed.
  ENTRY  Yesterday's close is above the average of the last 7 daily closes, that average is
         higher than the day before, and the regime is not FREE_FALL (or UNKNOWN).
  EXIT   A daily close below the 7-day average (sell at the next open); OR the regime turns
         FREE_FALL on any 15-minute bar; OR the stop is hit; OR 14 days pass.
  STOP   3 x daily volatility below entry (volatility of 14 daily returns).
  SIZE   0.5% risk; brake and position caps unchanged.
"""

from __future__ import annotations

import itertools
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from basebot.regimes.backtest import DAY_SECONDS, TokenData
from basebot.regimes.strategies import Plan
from basebot.regimes.tagger import Regime

NAME = "SLOW_TREND_DAILY"


@dataclass(frozen=True)
class DailyConfig:
    start_ts: int
    days: int
    universe_file: Path
    avg_days: int
    slope_lookback_days: int
    stop_vol_mult: float
    vol_days: int
    max_hold_days: int
    min_trades: int

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> DailyConfig:
        e = yaml.safe_load(Path(path).read_text())["experiments"]["slow_trend_daily"]
        start = datetime.fromisoformat(str(e["start"]).replace("Z", "+00:00"))
        return cls(
            int(start.timestamp()),
            int(e["days"]),
            Path(e["universe_file"]),
            int(e["avg_days"]),
            int(e["slope_lookback_days"]),
            float(e["stop_vol_mult"]),
            int(e["vol_days"]),
            int(e["max_hold_days"]),
            int(e["min_trades"]),
        )


def planner(cfg: DailyConfig, step: int) -> Callable[[TokenData, int], Plan | None]:
    per_day = DAY_SECONDS // step
    lag = cfg.slope_lookback_days

    def plan(t: TokenData, i: int) -> Plan | None:
        if t.bars[i].ts % DAY_SECONDS:  # decisions only when a UTC day has just closed
            return None
        need = (max(cfg.avg_days + lag, cfg.vol_days + 1)) * per_day
        if i < need or t.tags[i].regime in (Regime.FREE_FALL, Regime.UNKNOWN):
            return None
        days = max(cfg.avg_days + lag, cfg.vol_days + 1)
        daily = [t.bars[i - 1 - k * per_day].close for k in range(days)]  # newest first
        avg_now = statistics.fmean(daily[: cfg.avg_days])
        avg_before = statistics.fmean(daily[lag : lag + cfg.avg_days])
        last = daily[0]
        if not (last > avg_now > avg_before):
            return None
        rets = [a / b - 1 for a, b in itertools.pairwise(daily[: cfg.vol_days + 1]) if b > 0]
        vol = statistics.stdev(rets) if len(rets) == cfg.vol_days else 0.0
        stop = last * (1 - cfg.stop_vol_mult * vol)
        if vol <= 0 or stop <= 0:
            return None
        return Plan(
            strategy=NAME,
            atr=last * vol,
            stop=stop,
            risk_mult=1.0,
            max_hold_bars=cfg.max_hold_days * per_day,
            exit_daily_below_avg_days=cfg.avg_days,
            reason=f"daily close above rising {cfg.avg_days}-day average "
            f"(daily vol {vol * 100:.1f}%)",
        )

    return plan
