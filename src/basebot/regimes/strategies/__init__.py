"""One small file per regime strategy. Each starts with its rules in plain English.

Shared vocabulary:
  "last bar"  = the most recent CLOSED 15-minute bar. Decisions are made the moment a new
                bar opens, using closed bars only (same rule as the regime tagger).
  ATR         = average true range over 14 bars, in price units.
  Fill        = entries and time/regime exits fill at the new bar's open price; stops fill at
                the stop price, or at the open if the price gapped through it (worse).
  Every fill pays: pool fee + price impact + 0.7% safety haircut + $0.10 gas (per side).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from basebot.reflex.bars import Bar
from basebot.regimes.tagger import Tag


@dataclass(frozen=True)
class Params:
    """Every strategy number, read from config.yaml (strategies.numbers). The walk-forward
    may only change breakout_bars, trail_atr and zone_pct, and only to grid values."""

    breakout_bars: int
    trail_atr: float
    zone_pct: float
    max_hold_bars: int
    calm_stop_atr: float
    calm_trail_arm_atr: float
    ranging_range_bars: int
    ranging_stop_atr: float
    ranging_max_hold_bars: int
    nervous_stop_atr: float
    nervous_trail_arm_atr: float
    nervous_extra_trail_atr: float
    nervous_cooling_bars: int
    nervous_size_mult: float
    nervous_gap_bars: int
    nervous_entries_per_day: int

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> Params:
        n = yaml.safe_load(Path(path).read_text())["strategies"]["numbers"]
        vals: dict[str, Any] = {
            f.name: int(n[f.name]) if f.type == "int" else float(n[f.name]) for f in fields(cls)
        }
        return cls(**vals)


@dataclass(frozen=True)
class Plan:
    strategy: str
    atr: float  # ATR in price units when the plan was made (trailing uses this)
    stop: float  # initial stop price (always set: no position without a stop)
    risk_mult: float  # 1.0 = full size (0.5% risk), 0.5 = half size
    max_hold_bars: int  # time stop
    trail_arm_atr: float | None = None  # start trailing once up this many ATR
    trail_atr: float | None = None
    target: float | None = None  # exit when a bar closes at/above this
    exit_below_avg_bars: int | None = None  # exit when a bar closes below this average
    exit_daily_below_avg_days: int | None = None  # exit when a DAILY close is below its average
    exit_on_free_fall: bool = True
    reason: str = ""


def atr_price(tag: Tag, last_close: float) -> float | None:
    a = tag.measures.atr_pct_of_price
    return None if a is None else a / 100 * last_close


def breakout(bars: list[Bar], i: int, n: int) -> bool:
    """Last bar closed above the highest high of the n bars before it."""
    if i < n + 1:
        return False
    return bars[i - 1].close > max(b.high for b in bars[i - 1 - n : i - 1])
