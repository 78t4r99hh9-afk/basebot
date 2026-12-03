"""Forecaster training (page 9): samples, walk-forward, isotonic calibration, gates, model files.

One sample per Chart Reader setup, at the moment the agent would be asked:
  - when the 15m breakout candle closes (grade with the retest still pending), and
  - when a retest holds (grade with the retest in).
The label is the page-9 question, answered from the 1m candles that came after.
Only walk-forward test windows are ever reported. In-sample numbers are never shown.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import structlog
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from agents.chart import Bar, ChartRules, grade, history, load_bars
from agents.forecast import FEATURES, CoinSeries, ForecastRules, current_id, features, label
from core.night import Calendar
from core.regime import RegimeRules, raw_state

log = structlog.get_logger(agent="06 Forecast")
TFS = ("5m", "15m", "1h")


def load_all(con: sqlite3.Connection, coin: str, since: datetime, until: datetime) -> dict[str, list[Bar]]:
    return {tf: load_bars(con, coin, tf, since, until) for tf in TFS}


def btc_start(con: sqlite3.Connection) -> datetime | None:
    row = con.execute("SELECT MIN(ts) FROM candles WHERE coin='BTC' AND tf='1h'").fetchone()
    return datetime.fromisoformat(row[0]) if row and row[0] else None


def covered_coins(con: sqlite3.Connection, since: datetime, until: datetime, min_pct: float) -> list[str]:
    """Coins whose 1h candles reach back to `since` and fill at least min_pct of the hours up to `until`
    (a backfill that stopped half way leaves holes the features would read as quiet markets)."""
    hours = (until - since).total_seconds() / 3600
    rows = con.execute("SELECT coin, COUNT(*) FROM candles WHERE tf='1h' AND ts >= ? AND ts < ? GROUP BY coin "
                       "HAVING MIN(ts) <= ?", (since.isoformat(), until.isoformat(),
                                               (since + timedelta(hours=2)).isoformat())).fetchall()
    return sorted(c for c, n in rows if n >= hours * min_pct / 100)


@dataclass
class RegimeAt:
    """Regime as the desk would have read it at t: two readings 15 min apart must agree, else the earlier one."""

    btc: CoinSeries
    rules: RegimeRules
    every: timedelta
    cache: dict[datetime, str]

    def raw(self, t: datetime) -> str:
        if t not in self.cache:
            r = self.rules
            j, i = self.btc.s1h.at(t), self.btc.i1(t)
            n1h, n1m = r.atr_normal + r.atr_n + r.ema_bars + 2, int(max(r.chop_h, r.drop_h) * 60) + 1
            c1h = [(b.o, b.h, b.l, b.c) for b in self.btc.s1h.bars[max(0, j + 1 - n1h):j + 1]]
            c1m = [(b.o, b.h, b.l, b.c) for b in self.btc.m1[max(0, i + 1 - n1m):i + 1]]
            self.cache[t] = raw_state(r, c1h, c1m)[0]
        return self.cache[t]

    def __call__(self, t: datetime) -> str:
        now, before = self.raw(t), self.raw(t - self.every)
        return now if now == before else before


def samples(coin: str, bars: dict[str, list[Bar]], *, btc: CoinSeries, regime: RegimeAt, end: datetime,
            ctx: tuple[Calendar, ForecastRules, ChartRules]) -> list[dict[str, Any]]:
    cal, r, cr = ctx
    cs = CoinSeries.of(coin, bars, end, cr)
    breaks, _, _, s1h = history(coin, bars, end, cr)
    out = []
    for k, b in enumerate(breaks):
        moments = [(b.closes_at, replace(b, outcome="pending", decided=None, price=b.close, retest_ratio=None))]
        if b.outcome == "held" and b.decided:
            moments.append((b.decided, b))
        for t, setup in moments:
            g = grade(setup, breaks[:k], s1h, cr, vw=cs.vwap(cal.last_start(t), t),
                      mag=cs.magnet(t, cr.profile_h, cr.profile_bins))
            y = label(cs, t, r)
            if y is None:
                continue
            f = features(cs, btc, t, chart_grade=g.grade, regime=regime(t), cal=cal, r=r, cr=cr)
            out.append({"t": t, "coin": coin, "y": y, "grade": g.grade, **f})
    return out


def dataset(con: sqlite3.Connection, coins: Sequence[str], *, start: datetime, end: datetime,
            ctx: tuple[Calendar, ForecastRules, ChartRules], rr: RegimeRules) -> pd.DataFrame:
    cal, r, cr = ctx
    warm = timedelta(days=r.atr_days + 2)
    btc = CoinSeries.of("BTC", load_all(con, "BTC", start - warm, end), end, cr)
    regime = RegimeAt(btc, rr, timedelta(minutes=15), {})
    rows: list[dict[str, Any]] = []
    for coin in coins:
        got = samples(coin, load_all(con, coin, start - warm, end), btc=btc, regime=regime, end=end, ctx=ctx)
        rows += [x for x in got if x["t"] >= start]
        log.info("samples", coin=coin, n=len(got))
    df = pd.DataFrame(rows)
    return df.sort_values(["t", "coin"]).reset_index(drop=True) if len(df) else df


# ---------- fitting ----------

def fit(df: pd.DataFrame, r: ForecastRules) -> tuple[Any, dict[str, list[float]]]:
    """LightGBM on the older (100 - holdout)% of days, isotonic on the newest holdout% (time split, purged)."""
    days = (df.t - df.t.min()).dt.total_seconds() / 86400
    cut = days.max() * (1 - r.holdout_pct / 100)
    cut_t = df.t.min() + timedelta(days=float(cut))
    fit_part = df[df.t + r.horizon <= cut_t]
    hold = df[df.t >= cut_t]
    model = lgb.LGBMClassifier(n_estimators=r.trees, max_depth=r.depth, num_leaves=r.leaves, learning_rate=r.lr,
                               min_child_samples=r.min_child, random_state=0, deterministic=True, n_jobs=1,
                               verbose=-1)
    model.fit(fit_part[list(FEATURES)].astype(float), fit_part.y)
    raw = model.booster_.predict(hold[list(FEATURES)].astype(float))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, hold.y)
    return model.booster_, {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def predict(booster: Any, iso: dict[str, list[float]], df: pd.DataFrame) -> np.ndarray:
    return np.asarray(np.interp(booster.predict(df[list(FEATURES)].astype(float)), iso["x"], iso["y"]))


def metrics(y: np.ndarray, p: np.ndarray, min_p: float) -> dict[str, Any]:
    yes = p >= min_p
    return {"n": int(len(y)), "base_rate": float(y.mean()) if len(y) else None,
            "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
            "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None,
            "yes_n": int(yes.sum()), "yes_hit": float(y[yes].mean()) if yes.any() else None}


def walk_forward(df: pd.DataFrame, r: ForecastRules) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Train days [k, k+train), test [k+train, k+train+test), slide by `slide`. Test windows only."""
    t0 = df.t.min().normalize()
    windows, tested = [], []
    k = 0
    while True:
        tr_lo, tr_hi = t0 + timedelta(days=k), t0 + timedelta(days=k + r.wf_train)
        te_hi = tr_hi + timedelta(days=r.wf_test)
        if te_hi > df.t.max() + timedelta(days=1) - timedelta(hours=1):
            break
        train = df[(df.t >= tr_lo) & (df.t + r.horizon <= tr_hi)]        # purged: labels end before the test
        test = df[(df.t >= tr_hi) & (df.t < te_hi)].copy()
        if len(train) and len(test) and train.y.nunique() == 2:
            booster, iso = fit(train, r)
            test["p"] = predict(booster, iso, test)
            m = metrics(test.y.to_numpy(), test.p.to_numpy(), r.min_p)
            windows.append({"train": [str(tr_lo.date()), str((tr_hi - timedelta(days=1)).date())],
                            "test": [str(tr_hi.date()), str((te_hi - timedelta(days=1)).date())], **m})
            tested.append(test)
        k += r.wf_slide
    return windows, (pd.concat(tested) if tested else pd.DataFrame())


def calibration_table(tested: pd.DataFrame, r: ForecastRules) -> dict[str, Any]:
    """10 bins over p. A bin with enough samples must hit within `tolerance` points of its mean p."""
    bins = []
    for i in range(r.bins):
        lo, hi = i / r.bins, (i + 1) / r.bins
        inside = tested[(tested.p >= lo) & ((tested.p < hi) | ((i == r.bins - 1) & (tested.p <= hi)))] \
            if len(tested) else tested
        n = len(inside)
        mean_p = float(inside.p.mean()) if n else None
        hit = float(inside.y.mean()) if n else None
        judged = n >= r.min_bin_n
        ok = abs(hit - mean_p) * 100 <= r.tolerance if judged and hit is not None and mean_p is not None else None
        bins.append({"lo": lo, "hi": hi, "n": n, "mean_p": mean_p, "hit": hit, "judged": judged, "ok": ok})
    failed = [b for b in bins if b["ok"] is False]
    return {"bins": bins, "passed": not failed and any(b["judged"] for b in bins),
            "why": ("; ".join(f"bin {b['lo']:.1f}-{b['hi']:.1f}: hit {b['hit']:.2f} vs p {b['mean_p']:.2f}"
                              for b in failed) or ("no bin has enough test samples" if not any(
                                  b["judged"] for b in bins) else ""))}


def mean_report(windows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def avg(k: str) -> float | None:
        xs = [w[k] for w in windows if w.get(k) is not None]
        return float(sum(xs) / len(xs)) if xs else None
    return {"windows": len(windows), "n": sum(w["n"] for w in windows), "brier": avg("brier"), "auc": avg("auc"),
            "base_rate": avg("base_rate"), "yes_n": sum(w["yes_n"] for w in windows), "yes_hit": avg("yes_hit")}


# ---------- the whole run ----------

@dataclass(frozen=True)
class TrainResult:
    model_id: str
    activated: bool
    why: str
    report: dict[str, Any]


def train(con: sqlite3.Connection, folder: Path, now: datetime, *, ctx: tuple[Calendar, ForecastRules, ChartRules],
          rr: RegimeRules, config_hash: str) -> TrainResult:
    cal, r, _ = ctx
    if cal.in_window(now):
        raise RuntimeError("never trains during the night")
    end = now - r.horizon                                     # labels need the horizon after each sample
    warm = timedelta(days=r.atr_days + 1)
    first = btc_start(con)
    start = max(end - timedelta(days=r.train_days), first + warm) if first else end - timedelta(days=r.train_days)
    coins = covered_coins(con, start - warm, end, r.min_coverage)
    if not coins:
        raise RuntimeError(f"no coin has candles back to {start - warm:%Y-%m-%d}: run a backfill first")
    df = dataset(con, coins, start=start, end=now, ctx=ctx, rr=rr)
    df = df[df.t <= end]
    windows, tested = walk_forward(df, r)
    calib = calibration_table(tested, r)
    booster, iso = fit(df, r)
    report = {"wf": mean_report(windows), "windows": windows, "calibration": calib, "coins": coins,
              "samples": int(len(df)), "base_rate": float(df.y.mean()), "train": [str(start), str(end)],
              "train_days": round((end - start).total_seconds() / 86400, 1), "page_days": r.train_days}
    model_id = new_id(folder, cal.local(now).date().isoformat())
    stats = {f: [float(df[f].mean()), float(df[f].std())] for f in FEATURES if df[f].notna().any()}
    meta = {"model_id": model_id, "config_hash": config_hash, "features": list(FEATURES), "isotonic": iso,
            "calibration": calib, "feature_stats": stats, "walk_forward": report["wf"], "windows": windows,
            "coins": coins, "samples": report["samples"], "trained_at": now.isoformat()}
    save(folder, model_id, booster, meta)
    activated, why = gate(folder, model_id, meta)
    if activated:
        (folder / "CURRENT").write_text(model_id)
    prune(folder, r.keep)
    return TrainResult(model_id, activated, why, report)


def save(folder: Path, model_id: str, booster: Any, meta: dict[str, Any]) -> None:
    """models/<id>.lgb plus <id>.json: config hash, features, walk-forward report, calibration table."""
    folder.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(folder / f"{model_id}.lgb"))
    (folder / f"{model_id}.json").write_text(json.dumps(meta, indent=1, default=str))


def gate(folder: Path, model_id: str, meta: dict[str, Any]) -> tuple[bool, str]:
    """Calibration must pass, and the walk-forward Brier must not be worse than the current model's."""
    if not meta["calibration"]["passed"]:
        return False, f"calibration failed: {meta['calibration']['why']}"
    old = current_id(folder)
    if old and (folder / f"{old}.json").exists():
        old_brier = json.loads((folder / f"{old}.json").read_text())["walk_forward"]["brier"]
        new_brier = meta["walk_forward"]["brier"]
        if old_brier is not None and (new_brier is None or new_brier > old_brier):
            return False, f"worse than {old} on walk-forward (Brier {new_brier} vs {old_brier}): old model stays"
    return True, "passed calibration and walk-forward"


def new_id(folder: Path, day: str) -> str:
    n, model_id = 1, day
    while (folder / f"{model_id}.lgb").exists():
        n += 1
        model_id = f"{day}-{n}"
    return model_id


def prune(folder: Path, keep: int) -> None:
    """Keep the newest `keep` models; the CURRENT one is never deleted."""
    cur = current_id(folder)
    ids = sorted((p.stem for p in folder.glob("*.lgb")), key=lambda i: (folder / f"{i}.lgb").stat().st_mtime)
    for old in ids[:-keep] if len(ids) > keep else []:
        if old != cur:
            for ext in (".lgb", ".json"):
                (folder / f"{old}{ext}").unlink(missing_ok=True)


def rollback(folder: Path, model_id: str) -> None:
    if not (folder / f"{model_id}.lgb").exists():
        raise FileNotFoundError(f"no model {model_id} in {folder}")
    (folder / "CURRENT").write_text(model_id)


def fmt(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"

