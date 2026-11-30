"""Reads the regime settings from the master config.yaml (the owner-confirmed file).

Strict: a missing or out-of-range number refuses to start rather than guessing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field

from basebot.constants import HOURS_PER_DAY, SECONDS_PER_MINUTE

_STRICT = ConfigDict(frozen=True, extra="ignore")
Pct = Annotated[float, Field(ge=0, le=100)]
PosInt = Annotated[int, Field(ge=1)]


class RegimeParams(BaseModel):
    model_config = _STRICT
    atr_bars: PosInt
    min_history_days: PosInt
    trend_bars: PosInt
    high_window_bars: PosInt
    liquidity_sample_minutes: PosInt
    liquidity_window_hours: PosInt
    liquidity_max_age_minutes: PosInt
    liquidity_time_tolerance_minutes: PosInt


class FreeFallRule(BaseModel):
    model_config = _STRICT
    drop_from_24h_high_pct: Pct
    atr_percentile_min: Pct
    liquidity_drop_24h_pct: Pct


class NervousRule(BaseModel):
    model_config = _STRICT
    atr_percentile_min: Pct
    atr_percentile_jump: Pct
    jump_window_bars: PosInt


class CalmRule(BaseModel):
    model_config = _STRICT
    atr_percentile_max: Pct
    min_trend_slope_pct_per_bar: Annotated[float, Field(gt=0)]


class RangingRule(BaseModel):
    model_config = _STRICT
    atr_percentile_max: Pct
    flat_trend_slope_pct_per_bar: Annotated[float, Field(gt=0)]


class RegimeConfig(BaseModel):
    model_config = _STRICT
    bar_minutes: PosInt
    confirm_bars: PosInt
    params: RegimeParams
    free_fall: FreeFallRule
    nervous: NervousRule
    calm: CalmRule
    ranging: RangingRule
    stale_after_bars: PosInt
    max_disagreement_pct: Annotated[float, Field(gt=0)]

    @property
    def bar_seconds(self) -> int:
        return self.bar_minutes * SECONDS_PER_MINUTE

    @property
    def min_history_bars(self) -> int:
        minutes_per_day = HOURS_PER_DAY * SECONDS_PER_MINUTE  # 60 minutes per hour
        return self.params.min_history_days * minutes_per_day // self.bar_minutes


def _bar_minutes(text: str) -> int:
    n, unit = str(text).split()
    if not unit.startswith("minute"):
        raise ValueError(f"bar_size must be in minutes, got {text!r}")
    return int(n)


def load_regime_config(path: str | Path = "config.yaml") -> RegimeConfig:
    raw = yaml.safe_load(Path(path).read_text())
    rf = raw["regime_filter"]
    rg = rf["regimes"]
    cfg = RegimeConfig(
        bar_minutes=_bar_minutes(raw["timing"]["bar_size"]),
        confirm_bars=rf["switching"]["to_riskier_regime_needs_confirmation_bars"],
        params=rf["params"],
        free_fall=rg["FREE_FALL"]["thresholds"],
        nervous=rg["NERVOUS"]["thresholds"],
        calm=rg["CALM"]["thresholds"],
        ranging=rg["RANGING"]["thresholds"],
        stale_after_bars=raw["price_sources"]["stale_after_bars"],
        max_disagreement_pct=raw["price_sources"]["max_disagreement_pct"],
    )
    if cfg.calm.min_trend_slope_pct_per_bar != cfg.ranging.flat_trend_slope_pct_per_bar:
        raise ValueError("CALM and RANGING must share one trend-slope cutoff (no gap, no overlap)")
    return cfg
