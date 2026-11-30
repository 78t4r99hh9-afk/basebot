"""Small local model: logistic regression score -> isotonic calibration.

The calibration artifact records how it was fit and how it did out of sample.
`validity()` decides whether its probabilities may be called calibrated; the
reflex sets Decision.calibrated from that, and the risk layer rejects entries
from anything uncalibrated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from basebot.config import StrategyConfig
from basebot.reflex.features import FEATURE_NAMES

Arr = NDArray[np.float64]


def sigmoid(z: Arr) -> Arr:
    """1 / (1 + exp(-z)) without overflow."""
    return np.asarray(np.exp(-np.logaddexp(0, -z)))


def fit_logistic(x: Arr, y: Arr, l2: float, iterations: int) -> tuple[Arr, float]:
    """Newton-Raphson for L2-regularized logistic regression (bias unpenalized)."""
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.full(d + 1, l2)
    reg[-1] = 0.0
    for _ in range(iterations):
        p = sigmoid(xb @ w)
        g = xb.T @ (p - y) + reg * w
        h = (xb * (p * (1 - p))[:, None]).T @ xb + np.diag(reg)
        step = np.linalg.solve(h + np.eye(d + 1) * np.finfo(float).eps, g)
        w -= step
        if np.max(np.abs(step)) < np.sqrt(np.finfo(float).eps):
            break
    return w[:-1], float(w[-1])


@dataclass
class _Block:
    sum_y: float
    count: float
    max_score: float

    @property
    def mean(self) -> float:
        return self.sum_y / self.count

    def merge(self, later: _Block) -> _Block:
        return _Block(self.sum_y + later.sum_y, self.count + later.count, later.max_score)


def _pav(blocks: list[_Block]) -> list[_Block]:
    out: list[_Block] = []
    for b in blocks:
        while out and out[-1].mean >= b.mean:
            b = out.pop().merge(b)
        out.append(b)
    return out


def fit_isotonic(score: Arr, y: Arr, min_block: int) -> tuple[list[float], list[float]]:
    """Pool-adjacent-violators on sorted scores, then merge blocks smaller than
    `min_block` so sparse score ranges cannot produce extreme probabilities.
    Returns (block upper score bounds, block probabilities), both increasing."""
    order = np.argsort(score, kind="stable")
    blocks = _pav(
        [_Block(float(t), 1.0, float(s)) for s, t in zip(score[order], y[order], strict=True)]
    )
    merged: list[_Block] = []
    for b in blocks:
        merged.append(merged.pop().merge(b) if merged and merged[-1].count < min_block else b)
    if len(merged) > 1 and merged[-1].count < min_block:
        last = merged.pop()
        merged[-1] = merged[-1].merge(last)
    out = _pav(merged)  # merging can re-introduce order violations
    return [b.max_score for b in out], [b.mean for b in out]


def isotonic_predict(score: Arr, bounds: list[float], probs: list[float]) -> Arr:
    idx = np.searchsorted(np.asarray(bounds), score, side="left")
    idx = np.clip(idx, 0, len(probs) - 1)
    return np.asarray(probs)[idx]


# ---- metrics --------------------------------------------------------------------------


def brier(p: Arr, y: Arr) -> float:
    d = p - y
    return float(np.mean(d * d))


def reliability(p: Arr, y: Arr, bins: int) -> list[tuple[float, float, int]]:
    """(mean predicted, observed rate, count) per equal-width probability bin."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def ece(p: Arr, y: Arr, bins: int) -> float:
    rel = reliability(p, y, bins)
    n = len(p)
    return float(sum(c / n * abs(mp - oy) for mp, oy, c in rel)) if n else float("nan")


def _avg_ranks(x: Arr) -> Arr:
    """1-based ranks with ties sharing their average rank."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = float(np.mean((i + 1, j + 1)))  # average 1-based rank
        i = j + 1
    return ranks


def auc(p: Arr, y: Arr) -> float:
    """Mann-Whitney AUC with tie correction (constant predictions give 0.5)."""
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = _avg_ranks(np.concatenate([pos, neg]))
    min_rank_sum = np.arange(1, len(pos) + 1).sum()
    return float((ranks[: len(pos)].sum() - min_rank_sum) / (len(pos) * len(neg)))


# ---- artifact ---------------------------------------------------------------------------


# NaN (e.g. AUC with one class) and inf must survive a save/load round trip.
_ART = ConfigDict(frozen=True, ser_json_inf_nan="constants")


class SplitMetrics(BaseModel):
    model_config = _ART
    n: int
    base_rate: float
    brier: float
    ece: float
    auc: float
    n_above_floor: int
    win_rate_above_floor: float | None
    mean_net_ret_pct_above_floor: float | None
    mean_net_ret_pct_all: float | None
    reliability: list[tuple[float, float, int]]


class CalibrationArtifact(BaseModel):
    model_config = _ART

    created_at: datetime
    strategy_fingerprint: str
    features: tuple[str, ...]
    means: list[float]
    stds: list[float]
    weights: list[float]
    bias: float
    iso_bounds: list[float]
    iso_probs: list[float]
    confidence_floor: float
    train_window: tuple[datetime, datetime]
    test_window: tuple[datetime, datetime]
    n_pools: int
    train: SplitMetrics
    calibrate: SplitMetrics
    test: SplitMetrics

    def score(self, x: Arr) -> Arr:
        """Raw logistic score for rows of the full FEATURE_NAMES matrix."""
        cols = [FEATURE_NAMES.index(f) for f in self.features]
        z = (x[:, cols] - np.asarray(self.means)) / np.asarray(self.stds)
        return np.asarray(z @ np.asarray(self.weights) + self.bias)

    def predict(self, x: Arr) -> Arr:
        return isotonic_predict(self.score(x), self.iso_bounds, self.iso_probs)

    def validity(self, now: datetime, cfg: StrategyConfig) -> list[str]:
        """Reasons this artifact may NOT be treated as calibrated (empty = valid)."""
        c = cfg.calibration
        r: list[str] = []
        if self.strategy_fingerprint != cfg.fingerprint():
            r.append("strategy_config_changed")
        if now - self.created_at > timedelta(days=c.max_age_days):
            r.append("calibration_expired")
        if now < self.created_at:
            r.append("calibration_from_future")
        if self.test.n < c.min_test_samples:
            r.append("too_few_test_samples")
        if not self.test.ece <= c.max_ece:
            r.append("test_ece_too_high")
        if tuple(self.features) != tuple(cfg.model.features):
            r.append("feature_set_changed")
        return r

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: Path) -> CalibrationArtifact | None:
        if not path.exists():
            return None
        return cls.model_validate(json.loads(path.read_text()))
