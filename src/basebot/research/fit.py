"""Fit the reflex model and its calibration; report out-of-sample quality."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from basebot.config import RiskConfig, StrategyConfig
from basebot.reflex.features import FEATURE_NAMES
from basebot.reflex.model import (
    CalibrationArtifact,
    SplitMetrics,
    auc,
    brier,
    ece,
    fit_isotonic,
    fit_logistic,
    isotonic_predict,
    reliability,
)
from basebot.research.dataset import Samples, time_split

_PCT = 100


class FitError(Exception):
    pass


def _metrics(p: np.ndarray, s: Samples, floor: float, bins: int) -> SplitMetrics:
    above = p >= floor
    return SplitMetrics(
        n=len(s),
        base_rate=float(s.y.mean()) if len(s) else float("nan"),
        brier=brier(p, s.y) if len(s) else float("nan"),
        ece=ece(p, s.y, bins) if len(s) else float("nan"),
        auc=auc(p, s.y),
        n_above_floor=int(above.sum()),
        win_rate_above_floor=float(s.y[above].mean()) if above.any() else None,
        mean_net_ret_pct_above_floor=float(s.net_ret[above].mean() * _PCT) if above.any() else None,
        mean_net_ret_pct_all=float(s.net_ret.mean() * _PCT) if len(s) else None,
        reliability=reliability(p, s.y, bins) if len(s) else [],
    )


def fit(
    samples: Samples, n_pools: int, strat: StrategyConfig, risk: RiskConfig
) -> CalibrationArtifact:
    sp = time_split(samples, strat)
    tr, ca, te = samples.take(sp.train), samples.take(sp.calibrate), samples.take(sp.test)
    for name, part in (("train", tr), ("calibrate", ca), ("test", te)):
        if len(part) == 0 or (len(np.unique(part.y)) < len({0.0, 1.0}) and name != "test"):
            raise FitError(f"{name} split has {len(part)} samples / one class only")
    cols = [FEATURE_NAMES.index(f) for f in strat.model.features]
    x = tr.x[:, cols]
    means, stds = x.mean(axis=0), x.std(axis=0)
    stds = np.where(stds > 0, stds, 1.0)
    w, b = fit_logistic((x - means) / stds, tr.y, strat.model.l2, strat.model.newton_iterations)
    art0 = dict(
        features=tuple(strat.model.features),
        means=means.tolist(),
        stds=stds.tolist(),
        weights=w.tolist(),
        bias=b,
    )

    def raw(s: Samples) -> np.ndarray:
        z = (s.x[:, cols] - means) / stds
        return np.asarray(z @ w + b)

    bounds, probs = fit_isotonic(raw(ca), ca.y, strat.calibration.isotonic_min_block)
    floor, bins = risk.min_confidence, strat.calibration.reliability_bins

    def cal(s: Samples) -> np.ndarray:
        return isotonic_predict(raw(s), bounds, probs)

    def window(s: Samples) -> tuple[datetime, datetime]:
        return (
            datetime.fromtimestamp(int(s.ts.min()), UTC),
            datetime.fromtimestamp(int(s.ts.max()), UTC),
        )

    return CalibrationArtifact(
        created_at=datetime.now(UTC),
        strategy_fingerprint=strat.fingerprint(),
        iso_bounds=bounds,
        iso_probs=probs,
        confidence_floor=floor,
        train_window=window(tr),
        test_window=window(te) if len(te) else window(ca),
        n_pools=n_pools,
        train=_metrics(cal(tr), tr, floor, bins),
        calibrate=_metrics(cal(ca), ca, floor, bins),
        test=_metrics(cal(te), te, floor, bins),
        **art0,
    )
