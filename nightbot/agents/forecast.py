"""Agent 06 Forecaster (page 9): one number, p_win, that means what it says.

The question: for this setup, what is the probability that price hits +target_atr x ATR before -stop_atr x ATR
within horizon_h hours? ATR is the 1h ATR(14), the same one the Chart Reader measures breakouts with.

Features come only from candles closed by the decision time (a test checks it). Two page features have no
history to train on and are missing (NaN) in training AND live, so the model never leans on them:
trade count ratio (candles carry no trade counts) and Order Flow depth balance (no stored books yet).
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import structlog

from agents.base import Agent, Ctx, Vote
from agents.chart import Bar, ChartRules, Series, active, closed, grade, history, magnet
from core.config import Config
from core.night import Calendar

log = structlog.get_logger(agent="06 Forecast")
MS = 60_000
BASE = "5m"            # page 3 keeps 1m candles 30 days and 5m 180: the 120-day model must live on 5m
STEP = 5 * MS
FEATURES = ("ret_5m", "ret_15m", "ret_1h", "ret_4h", "atr_ratio", "volume_ratio", "trade_count_ratio",
            "vwap_dist_atr", "magnet_dist_atr", "chart_grade", "depth_balance", "regime", "session",
            "hour_of_night", "btc_ret_1h", "btc_atr_ratio")
GRADE_CODE = {"A": 0, "B": 1, "C": 2}
REGIME_CODE = {"TREND": 0, "CHOP": 1, "RISK-OFF": 2}


@dataclass(frozen=True)
class ForecastRules:
    target: float
    stop: float
    horizon: timedelta
    min_p: float
    trees: int
    depth: int
    train_days: int
    wf_train: int
    wf_test: int
    wf_slide: int
    bins: int
    tolerance: float
    drift_std: float
    drift_n: int
    keep: int
    top_n: int
    atr_days: int
    lr: float
    leaves: int
    min_child: int
    holdout_pct: float
    min_bin_n: int
    min_coverage: float
    yes_bar: float

    @classmethod
    def from_config(cls, cfg: Config) -> ForecastRules:
        g = cfg.get
        return cls(target=g("forecast.target_atr"), stop=g("forecast.stop_atr"),
                   horizon=timedelta(hours=g("forecast.horizon_h")), min_p=g("forecast.min_p_win"),
                   trees=g("forecast.trees"), depth=g("forecast.depth"), train_days=g("forecast.train_days"),
                   wf_train=g("forecast.wf_train_days"), wf_test=g("forecast.wf_test_days"),
                   wf_slide=g("forecast.wf_slide_days"), bins=g("forecast.calib_bins"),
                   tolerance=g("forecast.calib_tolerance_pts"), drift_std=g("forecast.drift_std"),
                   drift_n=g("forecast.drift_features"), keep=g("forecast.keep_models"),
                   top_n=g("forecast.top_features_shown"), atr_days=g("forecast.atr_ratio_days"),
                   lr=g("forecast.learning_rate"), leaves=g("forecast.num_leaves"),
                   min_child=g("forecast.min_child_samples"), holdout_pct=g("forecast.calib_holdout_pct"),
                   min_bin_n=g("forecast.calib_min_bin_n"), min_coverage=g("forecast.min_coverage_pct"),
                   yes_bar=g("chief.agent_over_score"))


# ---------- one coin's candles, indexed for "as of t" lookups ----------

@dataclass
class CoinSeries:
    """5m closes for returns, VWAP, volume and labels; 1h Series for ATR; 5m for the magnet. Built once per coin.
    (Field names say m1 for "the base series"; the base is BASE.)"""

    coin: str
    m1: Sequence[Bar]
    m1_end: list[int]                 # epoch ms of each 1m candle's close
    cum_pv: list[float]
    cum_v: list[float]
    s5: Sequence[Bar]
    s5_end: list[int]
    s1h: Series
    atr_cum: list[float]              # prefix sums of 1h ATR (None counted as 0) for the 7-day mean
    atr_n: list[int]
    vol_cum: list[float]

    @classmethod
    def of(cls, coin: str, bars: Mapping[str, Sequence[Bar]], now: datetime, cr: ChartRules) -> CoinSeries:
        m1 = s5 = closed(bars[BASE], BASE, now)
        s1h = Series.of("1h", closed(bars["1h"], "1h", now), cr)
        pv, v, ac, an, vc = [0.0], [0.0], [0.0], [0], [0.0]
        for b in m1:
            pv.append(pv[-1] + (b.h + b.l + b.c) / 3 * b.v)
            v.append(v[-1] + b.v)
        for a, b in zip(s1h.atr, s1h.bars, strict=True):
            ac.append(ac[-1] + (a or 0.0))
            an.append(an[-1] + (a is not None))
            vc.append(vc[-1] + b.v)
        ends = [ms(b.ts) + STEP for b in m1]
        return cls(coin, m1, ends, pv, v, s5, ends, s1h, ac, an, vc)

    def i1(self, t: datetime) -> int:
        """Index of the last base candle closed by t (-1 = none)."""
        return bisect.bisect_right(self.m1_end, ms(t)) - 1

    def price(self, t: datetime) -> float | None:
        i = self.i1(t)
        return self.m1[i].c if i >= 0 else None

    def ret(self, t: datetime, back: timedelta) -> float:
        now, then = self.price(t), self.price(t - back)
        return (now / then - 1) * 100 if now and then else math.nan

    def atr_ratio(self, t: datetime, days: int) -> tuple[float, float]:
        """(1h ATR as of t, ATR / its mean over the last `days`)."""
        j = self.s1h.at(t)
        a = self.s1h.atr[j] if j >= 0 else None
        k = max(0, j + 1 - days * 24)
        n = self.atr_n[j + 1] - self.atr_n[k]
        if a is None or n < days * 24:
            return math.nan, math.nan
        return a, a / ((self.atr_cum[j + 1] - self.atr_cum[k]) / n)

    def volume_ratio(self, t: datetime, days: int) -> float:
        j = self.s1h.at(t)
        i = self.i1(t)
        if j + 1 < days * 24 or i < 0:
            return math.nan
        avg_h = (self.vol_cum[j + 1] - self.vol_cum[j + 1 - days * 24]) / (days * 24)
        k = bisect.bisect_right(self.m1_end, ms(t) - 60 * MS) - 1
        last_h = self.cum_v[i + 1] - self.cum_v[k + 1]
        return last_h / avg_h if avg_h > 0 else math.nan

    def vwap(self, start: datetime, t: datetime) -> float | None:
        i, k = self.i1(t), bisect.bisect_left(self.m1_end, ms(start) + STEP) - 1
        v = self.cum_v[i + 1] - self.cum_v[k + 1]
        return (self.cum_pv[i + 1] - self.cum_pv[k + 1]) / v if i > k and v > 0 else None

    def magnet(self, t: datetime, hours: int, bins: int) -> float | None:
        hi = bisect.bisect_right(self.s5_end, ms(t))
        lo = bisect.bisect_left(self.s5_end, ms(t) - hours * 60 * MS)
        return magnet(self.s5[lo:hi], bins)


def ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


# ---------- features: only data closed by t ----------

def features(cs: CoinSeries, btc: CoinSeries, t: datetime, *, chart_grade: str | None, regime: str,
             cal: Calendar, r: ForecastRules, cr: ChartRules) -> dict[str, float]:
    price = cs.price(t)
    atr, atr_ratio = cs.atr_ratio(t, r.atr_days)
    _, btc_atr_ratio = btc.atr_ratio(t, r.atr_days)
    vw = cs.vwap(cal.last_start(t), t)
    mag = cs.magnet(t, cr.profile_h, cr.profile_bins)
    ok = price is not None and not math.isnan(atr) and atr > 0
    sessions = [s.name for _, _, s in cal.sessions]
    session = cal.session(t).name
    return {
        "ret_5m": cs.ret(t, timedelta(minutes=5)), "ret_15m": cs.ret(t, timedelta(minutes=15)),
        "ret_1h": cs.ret(t, timedelta(hours=1)), "ret_4h": cs.ret(t, timedelta(hours=4)),
        "atr_ratio": atr_ratio, "volume_ratio": cs.volume_ratio(t, r.atr_days), "trade_count_ratio": math.nan,
        "vwap_dist_atr": (price - vw) / atr if ok and vw and price else math.nan,
        "magnet_dist_atr": (mag - price) / atr if ok and mag and price else math.nan,
        "chart_grade": float(GRADE_CODE.get(chart_grade or "", len(GRADE_CODE))),
        "depth_balance": math.nan,
        "regime": float(REGIME_CODE.get(regime, REGIME_CODE["RISK-OFF"])),
        "session": float(sessions.index(session) if session in sessions else len(sessions)),
        "hour_of_night": float((cal.local(t).hour - cal.start.hour) % 24),
        "btc_ret_1h": btc.ret(t, timedelta(hours=1)), "btc_atr_ratio": btc_atr_ratio,
    }


def label(cs: CoinSeries, t: datetime, r: ForecastRules) -> int | None:
    """1 if +target x ATR comes before -stop x ATR within the horizon, 0 otherwise; None if the future isn't in
    the data yet. A candle that touches both counts as a loss (we can't know the order inside it)."""
    price = cs.price(t)
    atr, _ = cs.atr_ratio(t, r.atr_days)
    i = cs.i1(t)
    end = ms(t + r.horizon)
    if price is None or math.isnan(atr) or not cs.m1_end or cs.m1_end[-1] < end:
        return None
    up, down = price + r.target * atr, price - r.stop * atr
    for b in cs.m1[i + 1:]:
        if ms(b.ts) + STEP > end:
            break
        if b.l <= down:
            return 0
        if b.h >= up:
            return 1
    return 0


def live_grade(bars: Mapping[str, Sequence[Bar]], coin: str, now: datetime, *, cr: ChartRules,
               cs: CoinSeries, cal: Calendar) -> str | None:
    """The Chart Reader's grade for the live setup, computed here from the same code (agents never call each
    other). None = no live setup."""
    breaks, _, _, s1h = history(coin, bars, now, cr)
    setup = active(breaks, now, cr)
    if setup is None:
        return None
    return grade(setup, breaks[:-1], s1h, cr, vw=cs.vwap(cal.last_start(now), now),
                 mag=cs.magnet(now, cr.profile_h, cr.profile_bins)).grade


# ---------- the model on disk ----------

@dataclass
class Model:
    """A LightGBM booster plus its isotonic calibration, calibration table and feature stats."""

    model_id: str
    booster: Any
    meta: dict[str, Any]

    @classmethod
    def load(cls, folder: Path, model_id: str) -> Model:
        booster = lgb.Booster(model_file=str(folder / f"{model_id}.lgb"))
        return cls(model_id, booster, json.loads((folder / f"{model_id}.json").read_text()))

    def raw(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(rows))

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        iso = self.meta["isotonic"]
        return np.asarray(np.interp(raw, iso["x"], iso["y"]))

    def p_win(self, feats: Mapping[str, float]) -> tuple[float, list[tuple[str, float]]]:
        """Calibrated p_win and every feature's push (SHAP contribution on the raw score), biggest first."""
        row = np.array([[feats[f] for f in FEATURES]], dtype=float)
        p = float(self.calibrate(self.raw(row))[0])
        contrib = np.asarray(self.booster.predict(row, pred_contrib=True))[0][:-1]
        pushes = sorted(zip(FEATURES, contrib.tolist(), strict=True), key=lambda x: -abs(x[1]))
        return p, pushes

    def drifted(self, feats: Mapping[str, float], z: float) -> list[str]:
        out = []
        for f, (mean, std) in self.meta["feature_stats"].items():
            x = feats.get(f, math.nan)
            if not math.isnan(x) and std and std > 0 and abs(x - mean) / std > z:
                out.append(f)
        return out

    def bin_of(self, p: float) -> Mapping[str, Any] | None:
        return next((b for b in self.meta["calibration"]["bins"] if b["lo"] <= p < b["hi"] or
                     (b["hi"] >= 1 and p >= b["lo"])), None)


def current_id(folder: Path) -> str | None:
    f = folder / "CURRENT"
    return f.read_text().strip() if f.exists() else None


# ---------- the agent ----------

@dataclass
class Forecaster(Agent):
    """Reads ctx.data["bars"] (with "1m"), ["btc_bars"], ["regime"]. Votes only on a live Chart setup."""

    rules: ForecastRules
    chart: ChartRules
    cal: Calendar
    model: Model | None
    name: str = "06 Forecast"
    cache: dict[str, Any] = field(default_factory=dict)

    def run(self, ctx: Ctx) -> Vote:
        if self.model is None:
            return Vote(self.name, ctx.coin, "none", 0.0, False, ("no trained model yet",), 0.0)
        bars, btc_bars = ctx.data.get("bars"), ctx.data.get("btc_bars")
        if not bars or not btc_bars:
            return Vote(self.name, ctx.coin, "none", 0.0, False, ("no candles",), 0.0)
        cs = CoinSeries.of(ctx.coin, bars, ctx.now, self.chart)
        g = live_grade(bars, ctx.coin, ctx.now, cr=self.chart, cs=cs, cal=self.cal)
        if g is None:
            return Vote(self.name, ctx.coin, "none", 0.0, False, ("no live setup to forecast",), 0.0)
        btc = CoinSeries.of("BTC", btc_bars, ctx.now, self.chart)
        feats = features(cs, btc, ctx.now, chart_grade=g, regime=str(ctx.data.get("regime", "RISK-OFF")),
                         cal=self.cal, r=self.rules, cr=self.chart)
        return self.decide(ctx.coin, feats)

    def decide(self, coin: str, feats: Mapping[str, float]) -> Vote:
        assert self.model is not None
        r = self.rules
        p, pushes = self.model.p_win(feats)
        b = self.model.bin_of(p)
        hit = f"hit {b['hit']:.2f}" if b and b.get("hit") is not None else "hit n/a"
        where = f"bin {b['lo']:.2f}-{b['hi']:.2f} {hit}" if b else "no bin"
        drift = self.model.drifted(feats, r.drift_std)
        top = [f"{n} {'+' if c > 0 else '-'}" for n, c in pushes[:r.top_n]]
        levels = {"p_win": round(p, 4), "bin": where, "model_id": self.model.model_id, "top_features": top}
        if len(drift) >= r.drift_n:
            log.warning("drift", coin=coin, features=drift)
            return Vote(self.name, coin, "none", min(p, r.yes_bar), False,
                        (f"p {p:.2f} {where} -> no: drift on {', '.join(drift)}",), 0.0, levels=levels)
        yes = p >= r.min_p
        score = round(p, 4) if yes else min(round(p, 4), r.yes_bar)
        return Vote(self.name, coin, "buy" if yes else "none", score, False,
                    (f"p {p:.2f} {where} -> {'yes' if yes else 'no'}", f"top: {', '.join(top)}"), 0.0, levels=levels)
