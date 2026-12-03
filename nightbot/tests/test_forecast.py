"""Page 9 Forecaster: no feature sees the future, labels, walk-forward, calibration saved, gates, rollback."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agents.base import Ctx
from agents.chart import Bar, ChartRules
from agents.forecast import FEATURES, CoinSeries, Forecaster, ForecastRules, Model, current_id, features, label
from agents.forecast_train import calibration_table, fit, gate, predict, prune, rollback, save, walk_forward
from conftest import T0
from core import data
from core.config import Config
from core.night import Calendar

START = T0 - timedelta(days=10)
INPUTS = {"trade_count_ratio", "depth_balance", "chart_grade", "regime"}   # given, or missing by design


def walk_bars(days: int, seed: int = 0) -> dict[str, list[Bar]]:
    rng = np.random.default_rng(seed)
    px, out, prev = 100.0, [], 100.0
    for t in range(days * 1440):
        px *= math.exp(rng.normal(0, 0.0008))
        v = float(rng.uniform(5, 15))
        out.append(Bar(START + timedelta(minutes=t), prev, max(prev, px) * 1.0002, min(prev, px) * 0.9998, px, v))
        prev = px
    rows = [b._asdict() for b in out]
    bars: dict[str, list[Bar]] = {"1m": out}
    for tf in ("5m", "15m", "1h"):
        bars[tf] = [Bar(c["ts"], c["o"], c["h"], c["l"], c["c"], c["v"]) for c in data.aggregate(rows, tf, "X")]
    return bars


@pytest.fixture(scope="module")
def world() -> tuple[dict[str, list[Bar]], dict[str, list[Bar]]]:
    return walk_bars(10, 1), walk_bars(10, 2)


def ctx(cfg: Config) -> tuple[Calendar, ForecastRules, ChartRules]:
    return Calendar.from_config(cfg), ForecastRules.from_config(cfg), ChartRules.from_config(cfg)


def feats_at(cfg: Config, coin: dict[str, list[Bar]], btc: dict[str, list[Bar]], t: datetime, built_at: datetime
             ) -> dict[str, float]:
    cal, r, cr = ctx(cfg)
    cs, b = CoinSeries.of("X", coin, built_at, cr), CoinSeries.of("BTC", btc, built_at, cr)
    return features(cs, b, t, chart_grade="B", regime="CHOP", cal=cal, r=r, cr=cr)


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b)


TIMES = [START + timedelta(days=8, hours=h, minutes=7 + 5 * (h % 4)) for h in range(0, 40, 3)]


def test_no_feature_uses_data_after_the_decision_time(cfg: Config, world: Any) -> None:
    """Features built from every candle equal features built from candles closed by t only."""
    coin, btc = world
    end = START + timedelta(days=10)
    for t in TIMES:
        full, cut = feats_at(cfg, coin, btc, t, end), feats_at(cfg, coin, btc, t, t)
        bad = [f for f in FEATURES if not same(full[f], cut[f])]
        assert bad == [], f"{t}: {bad} read the future"


def test_shifting_every_feature_one_bar_changes_it(cfg: Config, world: Any) -> None:
    """Page 9 leakage test: one bar (1h) later, every computed feature must move for some sample."""
    coin, btc = world
    end = START + timedelta(days=10)
    moved = {f: False for f in FEATURES if f not in INPUTS}
    for t in TIMES:
        a, b = feats_at(cfg, coin, btc, t, end), feats_at(cfg, coin, btc, t + timedelta(hours=1), end)
        for f in moved:
            moved[f] |= not same(a[f], b[f])
    assert [f for f, m in moved.items() if not m] == []


def test_every_computed_feature_has_a_value_after_warm_up(cfg: Config, world: Any) -> None:
    coin, btc = world
    f = feats_at(cfg, coin, btc, TIMES[0], TIMES[0])
    assert [k for k in FEATURES if k not in INPUTS and math.isnan(f[k])] == []
    assert math.isnan(f["trade_count_ratio"]) and math.isnan(f["depth_balance"])


def path_label(cfg: Config, moves: list[tuple[float, float]]) -> int | None:
    """Flat week (ATR known), then 5m candles with (high, low) as multiples of ATR around the entry price."""
    _, r, cr = ctx(cfg)
    base = [Bar(START + timedelta(minutes=t), 100, 100.5, 99.5, 100, 1) for t in range(8 * 1440)]
    t0 = base[-1].ts + timedelta(minutes=1)
    rows = [b._asdict() for b in base]
    bars = {tf: [Bar(c["ts"], c["o"], c["h"], c["l"], c["c"], c["v"]) for c in data.aggregate(rows, tf, "X")]
            for tf in ("5m", "15m", "1h")}
    cs0 = CoinSeries.of("X", bars, t0, cr)
    atr, _ = cs0.atr_ratio(t0, r.atr_days)
    tail = [Bar(t0 + timedelta(minutes=5 * k), 100, 100 + hi * atr, 100 + lo * atr, 100, 1) for k, (hi, lo) in
            enumerate(moves)]
    bars["5m"] = bars["5m"] + tail
    return label(CoinSeries.of("X", bars, t0 + timedelta(days=1), cr), t0, r)


def test_label_is_the_page_9_question(cfg: Config) -> None:
    quiet = [(0.1, -0.1)] * 48                                             # 4 h of 5m candles
    assert path_label(cfg, [(1.6, -0.2)] + quiet) == 1                     # +1.5 ATR first
    assert path_label(cfg, [(0.2, -1.1)] + quiet) == 0                     # -1 ATR first
    assert path_label(cfg, [(1.6, -1.1)] + quiet) == 0                     # both in one candle: loss
    assert path_label(cfg, quiet) == 0                                     # 4 h, neither: loss
    assert path_label(cfg, quiet[:20]) is None                             # future not in the data yet
    assert path_label(cfg, [*quiet[:47], (1.6, 0.0)]) == 1                 # last candle of the horizon
    assert path_label(cfg, [*quiet, (1.6, 0.0)]) == 0                      # one candle too late


def synthetic(n: int = 3000, days: int = 120, seed: int = 0, signal: float = 1.0) -> pd.DataFrame:
    """A learnable world: y depends on ret_1h through a logistic curve, the rest is noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(0, 1, n) for f in FEATURES})
    df["t"] = pd.to_datetime([START + timedelta(days=float(x)) for x in np.sort(rng.uniform(0, days, n))], utc=True)
    p = 1 / (1 + np.exp(-(signal * 2 * df.ret_1h - 0.5)))
    df["y"] = (rng.uniform(0, 1, n) < p).astype(int)
    return df


def test_walk_forward_reports_test_windows_and_calibration_holds_on_a_learnable_world(cfg: Config) -> None:
    _, r, _ = ctx(cfg)
    windows, tested = walk_forward(synthetic(n=6000, signal=0.5), r)
    assert len(windows) == 3 and all(w["auc"] > 0.65 for w in windows)
    assert all(w["test"][0] > w["train"][1] for w in windows)              # test always after train
    table = calibration_table(tested, r)
    assert table["passed"], table["why"]


def test_noise_world_fails_honestly(cfg: Config) -> None:
    _, r, _ = ctx(cfg)
    windows, tested = walk_forward(synthetic(signal=0.0), r)
    assert all(abs(w["auc"] - 0.5) < 0.1 for w in windows)


def model_files(cfg: Config, folder: Path, model_id: str, brier: float, passed: bool = True) -> Model:
    _, r, _ = ctx(cfg)
    df = synthetic()
    booster, iso = fit(df, r)
    p = predict(booster, iso, df)
    meta = {"model_id": model_id, "config_hash": "x", "features": list(FEATURES), "isotonic": iso,
            "calibration": {**calibration_table(df.assign(p=p), r), "passed": passed, "why": "" if passed else "bad"},
            "feature_stats": {f: [0.0, 1.0] for f in FEATURES}, "walk_forward": {"brier": brier}}
    save(folder, model_id, booster, meta)
    return Model.load(folder, model_id)


def test_calibration_table_is_saved_with_every_model(cfg: Config, tmp_path: Path) -> None:
    m = model_files(cfg, tmp_path, "2026-11-29", 0.2)
    saved = json.loads((tmp_path / "2026-11-29.json").read_text())
    assert len(saved["calibration"]["bins"]) == 10 and saved["features"] == list(FEATURES)
    assert (tmp_path / "2026-11-29.lgb").exists() and m.meta["config_hash"] == "x"


def test_gates_keep_the_old_model(cfg: Config, tmp_path: Path) -> None:
    model_files(cfg, tmp_path, "old", 0.20)
    (tmp_path / "CURRENT").write_text("old")
    worse = model_files(cfg, tmp_path, "worse", 0.25).meta
    assert gate(tmp_path, "worse", worse)[0] is False
    ok, why = gate(tmp_path, "uncal", model_files(cfg, tmp_path, "uncal", 0.10, passed=False).meta)
    assert not ok and why.startswith("calibration failed")
    assert gate(tmp_path, "better", model_files(cfg, tmp_path, "better", 0.15).meta)[0] is True


def test_keep_8_and_roll_back(cfg: Config, tmp_path: Path) -> None:
    model_files(cfg, tmp_path, "m00", 0.2)
    (tmp_path / "CURRENT").write_text("m00")
    for i in range(1, 11):
        model_files(cfg, tmp_path, f"m{i:02d}", 0.2)
    prune(tmp_path, 8)
    left = sorted(p.stem for p in tmp_path.glob("*.lgb"))
    assert "m00" in left and len(left) == 9                                # 8 newest + the CURRENT one
    rollback(tmp_path, "m09")
    assert current_id(tmp_path) == "m09"
    with pytest.raises(FileNotFoundError):
        rollback(tmp_path, "m01")


def agent(cfg: Config, model: Model | None) -> Forecaster:
    cal, r, cr = ctx(cfg)
    return Forecaster(r, cr, cal, model)


def test_p_under_060_votes_no_and_drift_votes_no(cfg: Config, tmp_path: Path) -> None:
    m = model_files(cfg, tmp_path, "m", 0.2)
    base = {f: 0.0 for f in FEATURES}
    low = agent(cfg, m).decide("X", {**base, "ret_1h": -2.0})
    high = agent(cfg, m).decide("X", {**base, "ret_1h": 2.0})
    assert low.levels["p_win"] < 0.6 and low.score <= cfg.get("chief.agent_over_score") and "-> no" in low.reasons[0]
    assert high.levels["p_win"] >= 0.6 and high.score == pytest.approx(high.levels["p_win"], abs=1e-4)
    assert "-> yes" in high.reasons[0] and len(high.levels["top_features"]) == 3
    assert high.levels["top_features"][0].startswith("ret_1h")
    drifted = agent(cfg, m).decide("X", {**base, "ret_1h": 2.0, "ret_5m": 9.0, "atr_ratio": -9.0})
    assert "drift on" in drifted.reasons[0] and drifted.score <= cfg.get("chief.agent_over_score")


def test_no_model_no_vote(cfg: Config) -> None:
    v = agent(cfg, None).run(Ctx("X", T0, {}))
    assert v.score == 0.0 and v.reasons == ("no trained model yet",)
