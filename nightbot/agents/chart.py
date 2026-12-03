"""Agent 04 Chart Reader (page 7): only closed candles, only one thing it likes.

A clean 15m breakout with volume behind it, the 1h trend agreeing, and a 5m pullback that holds above the
old resistance. Everything else is a "no". It never decides on an open candle and never redraws a level.

Which ATR where (page 7 lists ATR on 5m and 1h only):
  1h ATR: breakout strength, magnet distance, "same level" for the false-break memory
  5m ATR: how close the retest has to touch the old resistance
"""

from __future__ import annotations

import bisect
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, NamedTuple

import structlog

from agents.base import Agent, Ctx, Vote
from core import db
from core.config import Config
from core.data import TF_MIN
from core.indicators import atr, clip01, ema, rsi

log = structlog.get_logger(agent="04 Chart")
GRADES = "ABC"


class Bar(NamedTuple):
    ts: datetime          # bucket start, UTC
    o: float
    h: float
    l: float              # noqa: E741 - candle low
    c: float
    v: float


@dataclass(frozen=True)
class ChartRules:
    ema_fast: int
    ema_mid: int
    ema_slow: int
    atr_n: int
    rsi_n: int
    profile_h: int
    profile_bins: int
    res_bars: int
    break_atr: float
    vol_mult: float
    vol_bars: int
    rsi_max: float
    wick_max: float
    magnet_atr: float
    pullback_n: int
    touch_atr: float
    retest_vol: float
    kill: timedelta
    fb_count: int
    fb_window: timedelta
    same_level_atr: float
    break_full: float
    vol_full: float
    room_full: float
    weights: Mapping[str, float]
    yes_bar: float

    @classmethod
    def from_config(cls, cfg: Config) -> ChartRules:
        g = cfg.get
        fast, mid, slow = g("chart.ema")
        return cls(ema_fast=fast, ema_mid=mid, ema_slow=slow, atr_n=g("chart.atr_period"), rsi_n=g("chart.rsi_period"),
                   profile_h=g("chart.volume_profile_h"), profile_bins=g("chart.profile_bins"),
                   res_bars=g("chart.resistance_bars_15m"), break_atr=g("chart.break_atr"),
                   vol_mult=g("chart.volume_mult"), vol_bars=g("chart.volume_avg_bars"), rsi_max=g("chart.rsi_max"),
                   wick_max=g("chart.wick_max_pct"), magnet_atr=g("chart.magnet_clear_atr"),
                   pullback_n=g("chart.pullback_max_5m_candles"), touch_atr=g("chart.retest_touch_atr"),
                   retest_vol=g("chart.retest_volume_mult"), kill=timedelta(hours=g("chart.retest_fail_kill_h")),
                   fb_count=g("chart.false_break_count"), fb_window=timedelta(hours=g("chart.false_break_window_h")),
                   same_level_atr=g("chart.same_level_atr"), break_full=g("chart.break_full_atr"),
                   vol_full=g("chart.volume_full_mult"), room_full=g("chart.room_full_atr"),
                   weights=g("chart.weights"), yes_bar=g("chief.agent_over_score"))


def end(b: Bar, tf: str) -> datetime:
    return b.ts + timedelta(minutes=TF_MIN[tf])


def closed(bars: Sequence[Bar], tf: str, now: datetime) -> list[Bar]:
    """Never decide on a candle that is still open. Candles come oldest first: a binary search finds the cut."""
    last = now - timedelta(minutes=TF_MIN[tf])
    lo, hi = 0, len(bars)
    while lo < hi:
        mid = (lo + hi) // 2
        if bars[mid].ts <= last:
            lo = mid + 1
        else:
            hi = mid
    return list(bars[:lo])


# ---------- indicators that need more than one candle list ----------

def vwap(c1m: Sequence[Bar]) -> float | None:
    """Typical-price VWAP over the 1m candles given (the night so far)."""
    vol = sum(b.v for b in c1m)
    return sum((b.h + b.l + b.c) / 3 * b.v for b in c1m) / vol if vol > 0 else None


def magnet(c5: Sequence[Bar], bins: int) -> float | None:
    """Volume profile: the price bin (bin centre) holding the most volume."""
    if not c5:
        return None
    lo, hi = min(b.l for b in c5), max(b.h for b in c5)
    if hi <= lo:
        return lo
    width = (hi - lo) / bins
    vol = [0.0] * bins
    for b in c5:
        vol[min(int(((b.h + b.l + b.c) / 3 - lo) / width), bins - 1)] += b.v
    top = max(range(bins), key=lambda i: (vol[i], -i))
    return lo + (2 * top + 1) * width / 2


@dataclass(frozen=True)
class Series:
    """One timeframe with its indicators, looked up "as of" a time (closed candles only)."""

    tf: str
    bars: Sequence[Bar]
    ends: list[datetime]
    atr: list[float | None]
    ema_mid: list[float | None]
    ema_slow: list[float | None]
    rsi: list[float | None]

    @classmethod
    def of(cls, tf: str, bars: Sequence[Bar], r: ChartRules) -> Series:
        closes = [b.c for b in bars]

        def pad(xs: list[float]) -> list[float | None]:
            """Indicator values lined up with their candles; None where there is not enough history yet."""
            return [None] * (len(bars) - len(xs)) + list(xs)

        d = timedelta(minutes=TF_MIN[tf])
        return cls(tf, bars, [b.ts + d for b in bars],
                   pad(atr([b.h for b in bars], [b.l for b in bars], closes, r.atr_n)),
                   pad(ema(closes, r.ema_mid)), pad(ema(closes, r.ema_slow)), pad(rsi(closes, r.rsi_n)))

    def at(self, t: datetime) -> int:
        """Index of the last candle closed by t (-1 = none)."""
        return bisect.bisect_right(self.ends, t) - 1


# ---------- breakouts ----------

@dataclass(frozen=True)
class Break:
    coin: str
    ts: datetime            # 15m breakout candle start
    level: float            # old resistance
    close: float
    atr1h: float
    strength: float         # (close - level) / 1h ATR
    vol_ratio: float
    rsi: float
    wick_pct: float
    volume: float
    outcome: str = "pending"            # pending / held / failed / expired
    decided: datetime | None = None     # when the outcome was known
    price: float = 0.0                  # close of the last candle looked at
    retest_ratio: float | None = None   # retest volume / breakout volume, per minute
    notes: tuple[str, ...] = ()

    @property
    def closes_at(self) -> datetime:
        return self.ts + timedelta(minutes=TF_MIN["15m"])


def find_breaks(coin: str, c15: Series, c1h: Series, r: ChartRules) -> list[Break]:
    """Every 15m candle that closed over the N-bar high by chart.break_atr x 1h ATR."""
    out = []
    bars = c15.bars
    for i in range(max(r.res_bars, r.vol_bars, r.rsi_n), len(bars)):
        b = bars[i]
        j = c1h.at(end(b, "15m"))
        a1h = c1h.atr[j] if j >= 0 else None
        rs = c15.rsi[i]
        if a1h is None or a1h <= 0 or rs is None:
            continue
        level = max(x.h for x in bars[i - r.res_bars:i])
        if b.c < level + r.break_atr * a1h:
            continue
        avg = sum(x.v for x in bars[i - r.vol_bars:i]) / r.vol_bars
        rng = b.h - b.l
        out.append(Break(coin, b.ts, level, b.c, a1h, (b.c - level) / a1h, b.v / avg if avg > 0 else 0.0, rs,
                         (b.h - max(b.o, b.c)) / rng * 100 if rng > 0 else 0.0, b.v, price=b.c))
    return out


def retest(brk: Break, c5: Series, now: datetime, r: ChartRules) -> Break:
    """Follow the next 3 closed 5m candles: held, failed, expired, or still pending."""
    start = bisect.bisect_left([b.ts for b in c5.bars], brk.closes_at)
    look = [k for k in range(start, len(c5.bars)) if c5.ends[k] <= now][:r.pullback_n]
    per_min_break = brk.volume / TF_MIN["15m"]
    notes: list[str] = []
    for k in look:
        b, a5 = c5.bars[k], c5.atr[k]
        if b.c < brk.level:
            return replace(brk, outcome="failed", decided=c5.ends[k], price=b.c, notes=(*notes, "retest closed below"))
        if a5 is not None and b.l <= brk.level + r.touch_atr * a5:
            ratio = (b.v / TF_MIN["5m"]) / per_min_break if per_min_break > 0 else 1.0
            if ratio < r.retest_vol:
                return replace(brk, outcome="held", decided=c5.ends[k], price=b.c, retest_ratio=ratio,
                               notes=tuple(notes))
            notes.append(f"heavy retest x{ratio:.2f}")
    if len(look) >= r.pullback_n:
        last = look[-1]
        return replace(brk, outcome="expired", decided=c5.ends[last], price=c5.bars[last].c,
                       notes=(*notes, "no pullback"))
    price = c5.bars[look[-1]].c if look else brk.close
    return replace(brk, price=price, notes=tuple(notes))


def history(coin: str, bars: Mapping[str, Sequence[Bar]], now: datetime, r: ChartRules
            ) -> tuple[list[Break], Series, Series, Series]:
    """Every breakout in the candles given, each followed to its outcome as of now. The same candles at the same
    moment give the same answer: the last call is remembered (the replay asks twice per tick)."""
    hit = _LAST.get("v")
    if hit is not None and hit[0] is bars and hit[1] == coin and hit[2] == now and hit[3] == r:
        got: tuple[list[Break], Series, Series, Series] = hit[4]
        return got
    out = _history(coin, bars, now, r)
    _LAST["v"] = (bars, coin, now, r, out)
    return out


_LAST: dict[str, Any] = {}


def _history(coin: str, bars: Mapping[str, Sequence[Bar]], now: datetime, r: ChartRules
             ) -> tuple[list[Break], Series, Series, Series]:
    s5, s15, s1h = (Series.of(tf, closed(bars[tf], tf, now), r) for tf in ("5m", "15m", "1h"))
    return [retest(b, s5, now, r) for b in find_breaks(coin, s15, s1h, r)], s5, s15, s1h


# ---------- grade and score ----------

@dataclass(frozen=True)
class Graded:
    brk: Break
    grade: str
    score: float
    veto: bool
    checks: Mapping[str, bool]
    parts: Mapping[str, float]
    levels: Mapping[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        b = self.brk
        return (f"grade {self.grade} close +{b.strength:.2f} ATR over {b.level:g}, vol x{b.vol_ratio:.1f}, "
                f"RSI {b.rsi:.0f} -> {self.score:.2f}")


def false_breaks(past: Sequence[Break], brk: Break, r: ChartRules) -> int:
    """Earlier failed breakouts of the same level within 48 h before this one."""
    tol = r.same_level_atr * brk.atr1h
    return sum(1 for p in past if p.outcome == "failed" and p.decided and p.decided <= brk.ts
               and brk.ts - p.decided <= r.fb_window and abs(p.level - brk.level) <= tol)


def grade(brk: Break, past: Sequence[Break], s1h: Series, r: ChartRules, *, vw: float | None,
          mag: float | None) -> Graded:
    """All six breakout rules, the three timeframes, the retest, then the grade letter and the score."""
    t = brk.decided or brk.closes_at
    j = s1h.at(t)
    e21, e50 = (s1h.ema_mid[j], s1h.ema_slow[j]) if j >= 0 else (None, None)
    px = brk.price
    room = (mag - px) / brk.atr1h if mag is not None and mag > px else None
    checks = {"break": brk.strength >= r.break_atr, "volume": brk.vol_ratio > r.vol_mult,
              "above_vwap_ema50": vw is not None and e50 is not None and px > vw and px > e50,
              "rsi": brk.rsi < r.rsi_max, "wick": brk.wick_pct < r.wick_max,
              "magnet_clear": room is None or room > r.magnet_atr}
    trend = e21 is not None and e50 is not None and e21 > e50
    rules_ok = all(checks.values())
    letter = "A" if rules_ok and trend and brk.outcome == "held" else \
        "B" if rules_ok and brk.outcome in ("pending", "held") else "C"
    if false_breaks(past, brk, r) >= r.fb_count:
        letter = GRADES[min(GRADES.index(letter) + 1, len(GRADES) - 1)]
    held = brk.outcome == "held" and brk.retest_ratio is not None
    parts = {"break_strength": clip01(brk.strength / r.break_full),
             "volume_ratio": clip01((brk.vol_ratio - 1) / (r.vol_full - 1)),
             "tf_alignment": (trend + (checks["break"] and checks["volume"]) + held) / 3,
             "retest_quality": clip01(1 - brk.retest_ratio) if held and brk.retest_ratio is not None else 0.0,
             "room_to_magnet": 1.0 if room is None else clip01(room / r.room_full)}
    score = round(sum(r.weights[k] * v for k, v in parts.items()), 4)
    veto = not checks["rsi"] or not checks["wick"]
    levels = {"resistance": brk.level, "break_ts": brk.ts.isoformat(), "vwap": vw, "magnet": mag,
              "ema21_1h": e21, "ema50_1h": e50, "grade": letter, "strength_atr": round(brk.strength, 3),
              "vol_ratio": round(brk.vol_ratio, 3), "rsi": round(brk.rsi, 2), "wick_pct": round(brk.wick_pct, 2),
              "outcome": brk.outcome, "room_atr": None if room is None else round(room, 3), "trend_1h": trend,
              "checks": dict(checks)}
    return Graded(brk, letter, score, veto, checks, parts, levels)


ALLOWED = {"A": ("TREND", "CHOP"), "B": ("TREND",), "C": ()}


def active(breaks: Sequence[Break], now: datetime, r: ChartRules) -> Break | None:
    """The setup that can still be traded: the latest breakout, inside its 3-candle 5m window."""
    if not breaks:
        return None
    b = breaks[-1]
    live = b.outcome in ("pending", "held") and now <= b.closes_at + r.pullback_n * timedelta(minutes=TF_MIN["5m"])
    return b if live else None


def killed(breaks: Sequence[Break], now: datetime, r: ChartRules) -> Break | None:
    """A retest that closed below the old resistance kills setups on this coin for 2 h."""
    return next((b for b in reversed(breaks) if b.outcome == "failed" and b.decided
                 and now - b.decided < r.kill), None)


# ---------- the agent ----------

@dataclass
class ChartReader(Agent):
    """Reads ctx.data["bars"] = {"5m", "15m", "1h", "1m_night"} (lists of Bar) and ctx.data["regime"]."""

    rules: ChartRules
    name: str = "04 Chart"

    def run(self, ctx: Ctx) -> Vote:
        bars = ctx.data.get("bars")
        if not bars:
            return Vote(self.name, ctx.coin, "none", 0.0, False, ("no candles",), 0.0)
        r = self.rules
        breaks, s5, _, s1h = history(ctx.coin, bars, ctx.now, r)
        dead = killed(breaks, ctx.now, r)
        setup = active(breaks, ctx.now, r)
        if setup is None or dead is not None:
            why = f"setup killed: retest failed at {dead.level:g}" if dead else "no live breakout"
            return Vote(self.name, ctx.coin, "none", 0.0, False, (why,), 0.0)
        day = ctx.now - timedelta(hours=r.profile_h)
        g = grade(setup, breaks[:-1], s1h, r, vw=vwap(closed(bars["1m_night"], "1m", ctx.now)),
                  mag=magnet([b for b in s5.bars if b.ts >= day], r.profile_bins))
        regime = str(ctx.data.get("regime", "RISK-OFF"))
        score = g.score if regime in ALLOWED[g.grade] else min(g.score, r.yes_bar)
        reasons = [g.line()]
        if regime not in ALLOWED[g.grade]:
            reasons.append(f"grade {g.grade} not allowed in {regime}")
        reasons += [f"failed: {k}" for k, ok in g.checks.items() if not ok]
        return Vote(self.name, ctx.coin, "buy" if not g.veto else "sell", score, g.veto, tuple(reasons), 0.0,
                    levels=g.levels)


# ---------- loading (main thread: the db stays on the thread that opened it) ----------

def load_bars(con: sqlite3.Connection, coin: str, tf: str, since: datetime, until: datetime) -> list[Bar]:
    rows = con.execute("SELECT ts,o,h,l,c,v FROM candles WHERE coin=? AND tf=? AND ts>=? AND ts<? ORDER BY ts",
                       (coin, tf, db.iso(since), db.iso(until))).fetchall()
    return [Bar(datetime.fromisoformat(ts), o, h, low, c, v) for ts, o, h, low, c, v in rows]


def chart_data(con: sqlite3.Connection, coin: str, now: datetime, night_start: datetime, r: ChartRules
               ) -> dict[str, list[Bar]]:
    """Enough history for the 48 h false-break memory plus warm-up for every indicator."""
    back = r.fb_window + timedelta(hours=r.profile_h)
    warm = timedelta(hours=max(r.ema_slow, r.atr_n) * 3)
    return {"5m": load_bars(con, coin, "5m", now - back, now), "15m": load_bars(con, coin, "15m", now - back, now),
            "1h": load_bars(con, coin, "1h", now - back - warm, now),
            "1m_night": load_bars(con, coin, "1m", night_start, now)}


@dataclass
class FalseBreakStore:
    """Writes every failed breakout with its level to the db (page 7). Runs on the loop thread, once per new
    closed 5m candle per coin; the agent itself never writes."""

    con: sqlite3.Connection
    rules: ChartRules
    seen: dict[str, datetime] = field(default_factory=dict)

    def update(self, coin: str, bars: Mapping[str, Sequence[Bar]], now: datetime) -> int:
        last = closed(bars["5m"], "5m", now)
        if not last or self.seen.get(coin) == last[-1].ts:
            return 0
        self.seen[coin] = last[-1].ts
        failed = [b for b in history(coin, bars, now, self.rules)[0] if b.outcome == "failed" and b.decided]
        self.con.executemany("INSERT OR IGNORE INTO false_breaks VALUES (?,?,?,?)",
                             [(coin, db.iso(b.ts), b.level, db.iso(b.decided)) for b in failed if b.decided])
        return len(failed)

    def recent(self, coin: str, now: datetime, window: timedelta) -> list[datetime]:
        """When each failed breakout of this coin was decided, within the window (for the debate's bear)."""
        rows = self.con.execute("SELECT decided FROM false_breaks WHERE coin=? AND decided>=? AND decided<=?",
                                (coin, db.iso(now - window), db.iso(now))).fetchall()
        return [datetime.fromisoformat(d) for (d,) in rows]
