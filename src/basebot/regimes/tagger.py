"""Regime tagger: one regime per 15-minute bar, from data that existed BEFORE the bar.

The tag for bar i is what the agent would know at the instant bar i opens:
  - price bars 0 .. i-1 (all closed), never bar i itself or anything later
  - on-chain liquidity samples taken strictly before bar i opened
`tests/test_regimes.py` and `python -m basebot.regimes proof` check this by scrambling
bar i and everything after it and confirming the tag does not change.

Rules (thresholds come from config.yaml, checked top to bottom, safest first):
  UNKNOWN    not enough history or missing data          -> no entries
  FREE_FALL  (drop from 24h high >= X AND ATR pct >= Y) OR liquidity down >= Z in 24h
  NERVOUS    ATR pct >= A, OR ATR pct rose >= B points in the last C bars,
             OR a calm downtrend (we only buy, so a falling market gets the careful mode)
  CALM       ATR pct < A and slope > +S % per bar
  RANGING    ATR pct < A and -S <= slope <= +S
Switching to a safer regime is immediate; to a riskier one needs N bars in a row.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from basebot.constants import SECONDS_PER_HOUR, SECONDS_PER_MINUTE
from basebot.reflex.bars import Bar
from basebot.regimes.config import RegimeConfig


class Regime(StrEnum):
    UNKNOWN = "UNKNOWN"
    FREE_FALL = "FREE_FALL"
    NERVOUS = "NERVOUS"
    RANGING = "RANGING"
    CALM = "CALM"


# Higher = riskier. UNKNOWN is the safest: it never allows an entry.
RISK_RANK = {
    r: rank
    for rank, r in enumerate(
        (Regime.UNKNOWN, Regime.FREE_FALL, Regime.NERVOUS, Regime.RANGING, Regime.CALM)
    )
}


@dataclass(frozen=True, slots=True)
class LiquiditySample:
    ts: int  # unix seconds of the block the sample was read at
    depth: float  # price-independent liquidity depth (see liquidity.py)


@dataclass(frozen=True, slots=True)
class Measures:
    bars_before: int
    atr_pct_of_price: float | None
    atr_percentile: float | None
    atr_percentile_jump: float | None
    trend_slope_pct_per_bar: float | None
    drop_from_24h_high_pct: float | None
    liquidity_change_24h_pct: float | None
    missing: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Tag:
    ts: int  # open time of the bar this tag applies to
    raw: Regime  # what the rules say for this bar alone
    regime: Regime  # after the switching rule (this is what strategies obey)
    measures: Measures
    rule: str  # which rule fired, in words
    switch: str  # what the switching rule did, in words

    @property
    def reason(self) -> str:
        m = self.measures

        def f(v: float | None, fmt: str) -> str:
            return "n/a" if v is None else format(v, fmt)

        nums = (
            f"ATR {f(m.atr_pct_of_price, '.2f')}% of price = pct {f(m.atr_percentile, '.0f')}"
            f" (2h jump {f(m.atr_percentile_jump, '+.0f')}); "
            f"slope {f(m.trend_slope_pct_per_bar, '+.3f')}%/bar; "
            f"drop from 24h high {f(m.drop_from_24h_high_pct, '.1f')}%; "
            f"liquidity 24h {f(m.liquidity_change_24h_pct, '+.1f')}%"
        )
        return f"{nums} -> {self.rule}; {self.switch}"


def _true_range_pct(prev_close: float, b: Bar) -> float:
    return (max(b.high, prev_close) - min(b.low, prev_close)) / prev_close * 100


def _slope_pct_per_bar(closes: Sequence[float]) -> float:
    """Least-squares straight line through the closes; slope as % of their mean price."""
    n = len(closes)
    xm = sum(range(n)) / n
    ym = sum(closes) / n
    sxx = sum((x - xm) * (x - xm) for x in range(n))
    sxy = sum((x - xm) * (y - ym) for x, y in enumerate(closes))
    return (sxy / sxx) / ym * 100


def _sample_before(samples: Sequence[LiquiditySample], keys: list[int], t: int) -> int | None:
    """Index of the latest sample taken strictly before time t."""
    j = bisect.bisect_left(keys, t) - 1
    return j if j >= 0 else None


def classify(m: Measures, cfg: RegimeConfig) -> tuple[Regime, str]:
    if m.missing:
        return Regime.UNKNOWN, "UNKNOWN: " + ", ".join(m.missing)
    assert m.atr_percentile is not None and m.atr_percentile_jump is not None
    assert m.trend_slope_pct_per_bar is not None and m.drop_from_24h_high_pct is not None
    assert m.liquidity_change_24h_pct is not None
    ff, nv, cm = cfg.free_fall, cfg.nervous, cfg.calm
    if m.liquidity_change_24h_pct <= -ff.liquidity_drop_24h_pct:
        return (
            Regime.FREE_FALL,
            f"FREE_FALL: liquidity down >= {ff.liquidity_drop_24h_pct:g}% in 24h",
        )
    if m.drop_from_24h_high_pct >= ff.drop_from_24h_high_pct and (
        m.atr_percentile >= ff.atr_percentile_min
    ):
        return Regime.FREE_FALL, (
            f"FREE_FALL: drop >= {ff.drop_from_24h_high_pct:g}% with ATR pct >= "
            f"{ff.atr_percentile_min:g}"
        )
    if m.atr_percentile >= nv.atr_percentile_min:
        return Regime.NERVOUS, f"NERVOUS: ATR pct >= {nv.atr_percentile_min:g}"
    if m.atr_percentile_jump >= nv.atr_percentile_jump:
        return Regime.NERVOUS, (
            f"NERVOUS: ATR pct rose >= {nv.atr_percentile_jump:g} pts in {nv.jump_window_bars} bars"
        )
    s = cm.min_trend_slope_pct_per_bar
    if m.trend_slope_pct_per_bar > s:
        return Regime.CALM, f"CALM: low volatility, slope > +{s:g}%/bar"
    if m.trend_slope_pct_per_bar >= -s:
        return Regime.RANGING, f"RANGING: low volatility, slope within +/-{s:g}%/bar"
    return Regime.NERVOUS, f"NERVOUS: calm downtrend, slope < -{s:g}%/bar (we only buy)"


class _Switch:
    """Safer: switch now. Riskier: only after `confirm` bars in a row that are all
    riskier than the current regime; then move to the safest of those bars."""

    def __init__(self, confirm: int) -> None:
        self.confirm = confirm
        self.cur = Regime.UNKNOWN
        self.streak: list[Regime] = []

    def step(self, raw: Regime) -> tuple[Regime, str]:
        if RISK_RANK[raw] <= RISK_RANK[self.cur]:
            self.streak = []
            if raw != self.cur:
                prev, self.cur = self.cur, raw
                return self.cur, f"switched {prev} -> {raw} immediately (safer)"
            return self.cur, "unchanged"
        self.streak.append(raw)
        if len(self.streak) < self.confirm:
            return self.cur, (
                f"stays {self.cur}: riskier {raw} needs {self.confirm} bars, "
                f"seen {len(self.streak)}"
            )
        target = min(self.streak, key=lambda r: RISK_RANK[r])
        prev, self.cur, self.streak = self.cur, target, []
        return self.cur, f"switched {prev} -> {target} after {self.confirm} confirming bars"


def tag_series(
    bars: Sequence[Bar], liquidity: Sequence[LiquiditySample], cfg: RegimeConfig
) -> list[Tag]:
    """One tag per bar. Tag i is computed from bars[:i] and liquidity samples taken
    before bars[i].ts. Bars must be normalized (sorted, gap-filled, one per step)."""
    p = cfg.params
    samples = sorted(liquidity, key=lambda s: s.ts)
    keys = [s.ts for s in samples]
    window = p.liquidity_window_hours * SECONDS_PER_HOUR
    max_lag = p.liquidity_max_age_minutes * SECONDS_PER_MINUTE

    atr_hist: list[float] = []  # sorted ATR values seen at earlier bars
    pct_by_bar: dict[int, float] = {}
    tr: list[float] = []  # true range % for bars 1..i-1
    sw = _Switch(cfg.confirm_bars)
    out: list[Tag] = []
    for i, bar in enumerate(bars):
        missing: list[str] = []
        if i >= 1:
            # bar i-1 just closed: its true range is now known (bar 0 has no previous close)
            prev = i - 1
            tr.append(_true_range_pct(bars[prev - 1].close, bars[prev]) if prev else math.nan)
        atr = atr_pct = pct = jump = slope = drop = liq = None
        valid_tr = tr[-p.atr_bars :]
        if len(valid_tr) == p.atr_bars and not any(math.isnan(x) for x in valid_tr):
            atr = sum(valid_tr) / p.atr_bars
            atr_pct = atr
        if i < cfg.min_history_bars:
            missing.append(
                f"only {i} bars of history, need {cfg.min_history_bars} ({p.min_history_days} days)"
            )
        if atr is not None:
            if atr_hist:
                lo = bisect.bisect_left(atr_hist, atr)
                hi = bisect.bisect_right(atr_hist, atr)
                pct = statistics.fmean((lo, hi)) / len(atr_hist) * 100  # mid-rank for ties
                pct_by_bar[i] = pct
            bisect.insort(atr_hist, atr)  # becomes history for LATER bars
        if pct is not None and (i - cfg.nervous.jump_window_bars) in pct_by_bar:
            jump = pct - pct_by_bar[i - cfg.nervous.jump_window_bars]
        if i >= p.trend_bars:
            slope = _slope_pct_per_bar([b.close for b in bars[i - p.trend_bars : i]])
        if i >= p.high_window_bars:
            hi_px = max(b.high for b in bars[i - p.high_window_bars : i])
            drop = (hi_px - bars[i - 1].close) / hi_px * 100

        now_j = _sample_before(samples, keys, bar.ts)
        if now_j is None or bar.ts - samples[now_j].ts > max_lag:
            missing.append("no recent on-chain liquidity reading")
        else:
            then_j = _sample_before(samples, keys, bar.ts - window + 1)
            if then_j is None or abs((bar.ts - window) - samples[then_j].ts) > max_lag:
                missing.append("no on-chain liquidity reading from 24h ago")
            elif samples[then_j].depth <= 0:
                missing.append("liquidity 24h ago was zero")
            else:
                liq = (samples[now_j].depth / samples[then_j].depth - 1) * 100
        for name, v in (
            ("ATR", pct),
            ("2h ATR change", jump),
            ("slope", slope),
            ("24h high", drop),
        ):
            if v is None and not missing:
                missing.append(f"{name} not computable yet")

        m = Measures(
            bars_before=i,
            atr_pct_of_price=atr_pct,
            atr_percentile=pct,
            atr_percentile_jump=jump,
            trend_slope_pct_per_bar=slope,
            drop_from_24h_high_pct=drop,
            liquidity_change_24h_pct=liq,
            missing=tuple(missing),
        )
        raw, rule = classify(m, cfg)
        regime, switch = sw.step(raw)
        out.append(Tag(bar.ts, raw, regime, m, rule, switch))
    return out
