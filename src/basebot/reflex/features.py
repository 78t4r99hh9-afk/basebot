"""Feature vectors from bars. One function, used by backtest, labels and live."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from basebot.config import FeaturesConfig
from basebot.constants import EMA_ALPHA_NUMERATOR
from basebot.reflex.bars import Bar

FEATURE_NAMES: Final = (
    "ret_short_pct",
    "ret_long_pct",
    "ema_gap_pct",
    "ema_fast_slope_pct",
    "vol_pct",
    "volume_ratio",
    "efficiency",
    "drawdown_from_high_pct",
)
_PCT = 100


def _ema(x: NDArray[np.float64], span: int) -> NDArray[np.float64]:
    a = EMA_ALPHA_NUMERATOR / (span + 1)
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = a * v + (1 - a) * acc
        out[i] = acc
    return out


def _rolling_sum(x: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    c = np.concatenate(([0.0], np.cumsum(x)))
    out = np.full(len(x), np.nan)
    out[n - 1 :] = c[n:] - c[:-n]
    return out


def _rolling_max(x: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        out[i] = x[i - n + 1 : i + 1].max()
    return out


def compute_features(bars: Sequence[Bar], cfg: FeaturesConfig) -> NDArray[np.float64]:
    """Matrix [len(bars), len(FEATURE_NAMES)]. Row i uses bars[0..i] only (no
    lookahead). Rows before min_history_bars are NaN."""
    n = len(bars)
    out = np.full((n, len(FEATURE_NAMES)), np.nan)
    if n == 0:
        return out
    close = np.array([b.close for b in bars])
    vol_usd = np.array([b.volume_usd for b in bars])
    logc = np.log(close)
    lr = np.concatenate(([0.0], np.diff(logc)))

    def ret(k: int) -> NDArray[np.float64]:
        r = np.full(n, np.nan)
        r[k:] = (close[k:] / close[:-k] - 1) * _PCT
        return r

    ef, es = _ema(close, cfg.ema_fast_bars), _ema(close, cfg.ema_slow_bars)
    slope = np.full(n, np.nan)
    slope[1:] = (ef[1:] / ef[:-1] - 1) * _PCT
    sq = _rolling_sum(lr * lr, cfg.vol_bars)
    s1 = _rolling_sum(lr, cfg.vol_bars)
    mean = s1 / cfg.vol_bars
    var = np.maximum(sq / cfg.vol_bars - mean * mean, 0.0)
    vol = np.sqrt(var) * _PCT
    recent = _rolling_sum(vol_usd, cfg.volume_bars) / cfg.volume_bars
    base = _rolling_sum(vol_usd, cfg.volume_baseline_bars) / cfg.volume_baseline_bars
    with np.errstate(divide="ignore", invalid="ignore"):
        vratio = np.where(base > 0, recent / base, 0.0)
    k = cfg.efficiency_bars
    path = _rolling_sum(np.abs(lr), k)
    net = np.full(n, np.nan)
    net[k:] = np.abs(logc[k:] - logc[:-k])
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = np.where(path > 0, net / path, 0.0)
    hi = _rolling_max(np.array([b.high for b in bars]), cfg.high_bars)
    dd = (1 - close / hi) * _PCT

    cols = [
        ret(cfg.ret_short_bars),
        ret(cfg.ret_long_bars),
        (ef / es - 1) * _PCT,
        slope,
        vol,
        vratio,
        eff,
        dd,
    ]
    for j, c in enumerate(cols):
        out[:, j] = c
    out[: cfg.min_history_bars - 1] = np.nan
    return out


def as_dict(row: NDArray[np.float64]) -> dict[str, float]:
    return {name: float(v) for name, v in zip(FEATURE_NAMES, row, strict=True)}


def is_complete(row: NDArray[np.float64]) -> bool:
    return bool(np.all(np.isfinite(row)))
