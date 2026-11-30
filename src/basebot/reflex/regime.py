"""Rule-based regime detector over a feature row."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from basebot.config import Regime, RegimeConfig
from basebot.reflex.features import FEATURE_NAMES, is_complete

_I = {n: i for i, n in enumerate(FEATURE_NAMES)}


def classify(row: NDArray[np.float64], cfg: RegimeConfig) -> Regime:
    if not is_complete(row):
        return Regime.UNKNOWN
    if row[_I["vol_pct"]] > cfg.high_vol_pct_per_bar:
        return Regime.HIGH_VOL
    gap, eff = row[_I["ema_gap_pct"]], row[_I["efficiency"]]
    if eff >= cfg.trend_min_efficiency:
        if gap >= cfg.trend_min_ema_gap_pct:
            return Regime.TREND_UP
        if gap <= -cfg.trend_min_ema_gap_pct:
            return Regime.TREND_DOWN
    return Regime.CHOP


def classify_all(feats: NDArray[np.float64], cfg: RegimeConfig) -> list[Regime]:
    return [classify(r, cfg) for r in feats]
