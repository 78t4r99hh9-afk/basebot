"""Step 16: the morning self-review and the agent scorecard. The desk grades its own agents every morning.

"Right" = the price reached +1 ATR (15m) before -1 ATR after the YES, within right_horizon_h, traded or not; if one
1m candle reaches both, it counts as wrong (worst case first). A YES repeats every 5 s while it stays a YES: one
per agent per coin per yes_gap_min is counted. The review is at most 8 lines, never blames the market, names a rule,
a number and an agent, or says "no change". Its one suggestion is never applied by itself: the owner says ok or no.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from agents.chart import Bar
from core import db
from core.clock import to_local
from core.config import Config
from core.indicators import atr
from report.journal import Trade

Candles = Callable[[str, str, datetime, datetime], list[Bar]]          # coin, tf, since, until


@dataclass(frozen=True)
class ReviewRules:
    days: int
    up: float
    down: float
    max_lines: int
    best: int
    worst: int
    drift_days: int
    drift_pts: float
    gap: timedelta
    horizon: timedelta
    atr_n: int
    over: float
    weight_step: float
    lessons: int
    tz: str

    @classmethod
    def from_config(cls, cfg: Config) -> ReviewRules:
        g = cfg.get
        return cls(days=g("journal.scorecard_days"), up=g("journal.right_up_atr"), down=g("journal.right_down_atr"),
                   max_lines=g("journal.review_max_lines"), best=g("journal.review_best"),
                   worst=g("journal.review_worst"), drift_days=g("journal.drift_short_days"),
                   drift_pts=g("journal.drift_drop_pts"), gap=timedelta(minutes=g("journal.yes_gap_min")),
                   horizon=timedelta(hours=g("journal.right_horizon_h")), atr_n=g("chart.atr_period"),
                   over=g("chief.agent_over_score"), weight_step=g("chief.weight_step_max"),
                   lessons=g("journal.weekly_lessons"), tz=g("desk.timezone"))


@dataclass(frozen=True)
class Outcome:
    right: bool
    best_atr: float          # the most it went up, in ATR, before -1 ATR (or the horizon)


@dataclass
class Outcomes:
    """+1 ATR before -1 ATR, from candles only (nothing from the agents)."""

    candles: Candles
    r: ReviewRules
    cache: dict[tuple[str, datetime], Outcome | None] = field(default_factory=dict)

    def atr_at(self, coin: str, t: datetime) -> float:
        bars = [b for b in self.candles(coin, "15m", t - timedelta(days=2), t) if b.ts + timedelta(minutes=15) <= t]
        if len(bars) <= self.r.atr_n:
            return 0.0
        return atr([b.h for b in bars], [b.l for b in bars], [b.c for b in bars], self.r.atr_n)[-1]

    def at(self, coin: str, t: datetime) -> Outcome | None:
        key = (coin, t)
        if key not in self.cache:
            self.cache[key] = self.compute(coin, t)
        return self.cache[key]

    def compute(self, coin: str, t: datetime) -> Outcome | None:
        a = self.atr_at(coin, t)
        bars = self.candles(coin, "1m", t, t + self.r.horizon)
        if a <= 0 or not bars:
            return None
        ref, best = bars[0].o, 0.0
        for b in bars:
            if b.l <= ref - self.r.down * a:
                return Outcome(False, best)
            best = max(best, (b.h - ref) / a)
            if best >= self.r.up:
                return Outcome(True, best)
        return Outcome(False, best)


def yes_votes(con: sqlite3.Connection, since: datetime, until: datetime, r: ReviewRules
              ) -> list[tuple[datetime, str, str]]:
    """(ts, coin, agent) for every YES of the voters 03-08, one per agent per coin per r.gap."""
    rows = con.execute("SELECT ts, coin, agent FROM votes WHERE ts>=? AND ts<? AND score>? AND veto=0 AND agent NOT "
                       "LIKE '09%' ORDER BY ts", (db.iso(since), db.iso(until), r.over)).fetchall()
    out: list[tuple[datetime, str, str]] = []
    last: dict[tuple[str, str], datetime] = {}
    for ts, coin, agent in rows:
        t = datetime.fromisoformat(ts)
        k = (coin, agent)
        if k in last and t - last[k] < r.gap:
            continue
        last[k] = t
        out.append((t, coin, agent))
    return out


@dataclass(frozen=True)
class Card:
    agent: str
    yes: int
    right: int

    @property
    def precision(self) -> float | None:
        return self.right / self.yes if self.yes else None


def scorecard(con: sqlite3.Connection, out: Outcomes, since: datetime, until: datetime, r: ReviewRules
              ) -> dict[str, Card]:
    yes: dict[str, int] = defaultdict(int)
    right: dict[str, int] = defaultdict(int)
    for t, coin, agent in yes_votes(con, since, until, r):
        o = out.at(coin, t)
        if o is None:
            continue
        yes[agent] += 1
        right[agent] += int(o.right)
    return {a: Card(a, yes[a], right[a]) for a in sorted(yes)}


def scorecard_lines(night: dict[str, Card], long: dict[str, Card], days: int) -> list[str]:
    out = [f"{'AGENT':<14}{'YES':>5}{'RIGHT':>7}{'PREC':>7}   {days}-day: YES RIGHT PREC"]
    for a in sorted(set(night) | set(long)):
        n, lg = night.get(a, Card(a, 0, 0)), long.get(a, Card(a, 0, 0))
        out.append(f"{a:<14}{n.yes:>5}{n.right:>7}{prec(n):>7}   {lg.yes:>12}{lg.right:>6}{prec(lg):>5}")
    return out


def prec(c: Card) -> str:
    return f"{c.precision:.2f}" if c.precision is not None else "-"


def drift(short: dict[str, Card], long: dict[str, Card], r: ReviewRules) -> list[tuple[str, float, float]]:
    """Agents whose short-window precision dropped drift_pts points below their long-window precision."""
    out = []
    for a, s in short.items():
        lg = long.get(a)
        if s.precision is None or lg is None or lg.precision is None:
            continue
        if (lg.precision - s.precision) * 100 >= r.drift_pts:
            out.append((a, s.precision, lg.precision))
    return out


@dataclass(frozen=True)
class Missed:
    ts: datetime
    coin: str
    by: str
    why: str
    best_atr: float


def missed(skips: Sequence[tuple[datetime, str, str, str]], out: Outcomes) -> list[Missed]:
    """Skipped setups that would have been right, best first."""
    got = []
    for t, coin, by, why in skips:
        o = out.at(coin, t)
        if o is not None and o.right:
            got.append(Missed(t, coin, by, why, o.best_atr))
    return sorted(got, key=lambda m: -m.best_atr)


def name(agent: str) -> str:
    return agent[3:] if agent[:2].isdigit() else agent


def review(trades: Sequence[Trade], skipped: Sequence[tuple[datetime, str, str, str]], miss: Sequence[Missed],
           long: dict[str, Card], drifts: Sequence[tuple[str, float, float]], *, weights: dict[str, float],
           r: ReviewRules) -> tuple[list[str], str]:
    """(the review lines, the one suggestion). Never more than r.max_lines lines."""
    lines = []
    wins = sorted((t for t in trades if t.pnl_usd > 0), key=lambda t: -t.r)[:r.best]
    losses = sorted((t for t in trades if t.pnl_usd <= 0), key=lambda t: t.r)[:r.worst]
    if wins:
        lines.append("Worked: " + "; ".join(f"{t.coin} {t.r:+.2f} R ({', '.join(name(a) for a in t.yes) or '-'} "
                                             "said yes)" for t in wins))
    for t in losses:
        culprit = min(t.yes, key=lambda a: long[a].precision or 0.0 if a in long else 1.0, default=None)
        lines.append(f"Didn't: {t.coin} {t.r:+.2f} R ({t.reason})" + (
            f": {name(culprit)} should have stopped it ({prec(long[culprit])} precision over {r.days} days)"
            if culprit and culprit in long else ": no agent said no"))
    if not trades:
        lines.append(f"No trades. {len(skipped)} setups skipped, {len(miss)} of them went +{r.up:g} ATR before "
                     f"-{r.down:g} ATR.")
    if miss:
        m = miss[0]
        lines.append(f"Missed: {m.coin} at {to_local(m.ts, r.tz):%H:%M} went +{m.best_atr:.1f} ATR first; "
                     f"stopped by {m.by} ({m.why[:90]})")
    for a, s, lg in drifts:
        lines.append(f"Drift: {name(a)} {r.drift_days}-day precision {s:.2f} vs {lg:.2f} over {r.days} days")
    tip = suggestion(miss, skipped, drifts, weights, r)
    lines.append(f"Suggestion: {tip}")
    return lines[:r.max_lines - 1] + lines[-1:] if len(lines) > r.max_lines else lines, tip


def suggestion(miss: Sequence[Missed], skipped: Sequence[tuple[datetime, str, str, str]],
               drifts: Sequence[tuple[str, float, float]], weights: dict[str, float], r: ReviewRules) -> str:
    """One suggestion with numbers, or "no change". Never applied by itself."""
    if drifts:
        a, s, lg = drifts[0]
        w = weights.get(a[:2], 1.0)
        return (f"lower {name(a)}'s weight {w:.2f} -> {max(w - r.weight_step, 0):.2f} ({r.drift_days}-day "
                f"precision {s:.2f} vs {lg:.2f}). Reply ok or no.")
    if miss:
        by: dict[str, list[Missed]] = defaultdict(list)
        for m in miss:
            by[m.by].append(m)
        who, ms = max(by.items(), key=lambda kv: len(kv[1]))
        total = sum(1 for s in skipped if s[2] == who)
        rule = ms[0].why.split(":", 1)[1].strip()[:60] if ":" in ms[0].why else ms[0].why[:60]
        if len(ms) * 2 > total and len(ms) >= 2:
            return (f"{who} stopped {len(ms)} of its {total} skips that went +{r.up:g} ATR first (rule: {rule}). "
                    "Look at that rule with me; nothing changes until you say ok.")
    return "no change."


def save_suggestion(con: sqlite3.Connection, night: str, now: datetime, text: str) -> None:
    con.execute("INSERT INTO journal VALUES (?,?,?,?)",
                (night, db.iso(now), "suggestion", json.dumps({"text": text, "status": "waiting for ok or no"})))


def weekly(trades: Sequence[Trade], lessons: Sequence[str], r: ReviewRules) -> list[str]:
    """Sunday: R by day, by regime, by agent (trades it said yes to), and the week's lessons."""
    def by(key: Callable[[Trade], Sequence[str]]) -> str:
        acc: dict[str, float] = defaultdict(float)
        for t in trades:
            for k in key(t):
                acc[k] += t.r
        return ", ".join(f"{k} {v:+.1f}" for k, v in sorted(acc.items())) or "-"

    return [f"R by day: {by(lambda t: [f'{t.opened:%a}'])}", f"R by regime: {by(lambda t: [t.regime or '?'])}",
            f"R by agent: {by(lambda t: [name(a) for a in t.yes])}",
            *[f"Lesson: {x}" for x in list(dict.fromkeys(lessons))[:r.lessons]]]
