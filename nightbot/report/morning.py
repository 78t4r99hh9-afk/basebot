"""Step 18: the morning report (07:05 local, also saved as .md). The report I read with coffee, in the page's
eight lines: the night and its regime changes; trades, wins and losses, PnL and R; the best trade and why it was
taken; the worst trade and who said yes; skips and who stopped them; the best missed setup; the agents' precision;
the one suggestion (or none).

It never hides a loss in an average (the worst trade is always its own line), never blames the market (it names the
rule that let it through) and never projects a month from one night.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from core.clock import to_local
from core.config import Config
from report import journal, review


def regime_path(con: sqlite3.Connection, night: str, tz: str) -> str:
    """TREND → CHOP 03:40: every change of the regime during the night, with its local time."""
    out, last = [], None
    for ts, state in con.execute("SELECT ts, MIN(regime) FROM votes WHERE night=? GROUP BY ts ORDER BY ts", (night,)):
        if state != last:
            out.append(state if last is None else f"→ {state} {to_local(datetime.fromisoformat(ts), tz):%H:%M}")
            last = state
    return " ".join(out) or "?"


def entry_why(con: sqlite3.Connection, t: journal.Trade, night: str) -> str:
    row = con.execute("SELECT why FROM decisions WHERE night=? AND coin=? AND action='BUY' AND ts<=? ORDER BY ts DESC "
                      "LIMIT 1", (night, t.coin, t.opened.isoformat())).fetchone()
    return (row[0].split(" | ")[0] if row else "")[:40]


def build(con: sqlite3.Connection, night: str, *, trades: Sequence[journal.Trade],
          skips: Sequence[tuple[datetime, str, str, str]], miss: Sequence[review.Missed],
          card: dict[str, review.Card], tip: str, tz: str, alarm: str | None = None) -> list[str]:
    wins = sum(t.pnl_usd > 0 for t in trades)
    net = sum(t.pnl_usd for t in trades)
    lines = [f"NIGHT {night} · {regime_path(con, night, tz)}",
             f"trades {len(trades)} · {wins}W {len(trades) - wins}L · {journal.money(net)} · "
             f"{sum(t.r for t in trades):+.1f}R"]
    if trades:
        best, worst = max(trades, key=lambda t: t.r), min(trades, key=lambda t: t.r)
        lines.append(f"best  {best.coin} {best.r:+.2f}R  {entry_why(con, best, night)}")
        lines.append(f"worst {worst.coin} {worst.r:+.2f}R  {worst.reason}, said yes: "
                     f"{', '.join(review.name(a) for a in worst.yes) or '-'}")
    by: dict[str, int] = {}
    for s in skips:
        by[s[2]] = by.get(s[2], 0) + 1
    lines.append(f"skips {len(skips)}" + "".join(f" · {k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])))
    if miss:
        m = miss[0]
        lines.append(f"missed {m.coin} +{m.best_atr:.1f} ATR ({m.why[:60]})")
    ranked = sorted((c for c in card.values() if c.precision is not None), key=lambda c: -(c.precision or 0))
    lines.append("agents: " + (", ".join(f"{review.name(c.agent)} {c.precision:.2f}" for c in ranked[:3]) or "no YES "
                               "votes to grade"))
    if alarm:
        lines.append(alarm)
    lines.append(f"suggest: {'none' if tip.startswith('no change') else tip}")
    return lines


def no_trade_alarm(con: sqlite3.Connection, night: str, n: int) -> str | None:
    """Page 20 troubleshooting: no trades for n nights in a row -> which agent vetoed most, with counts. It only
    shows; it never loosens anything."""
    nights = [x for (x,) in con.execute("SELECT DISTINCT night FROM decisions WHERE night<=? ORDER BY night DESC "
                                        "LIMIT ?", (night, n))]
    if len(nights) < n:
        return None
    marks = ",".join("?" * len(nights))
    if con.execute(f"SELECT COUNT(*) FROM positions WHERE night IN ({marks})", nights).fetchone()[0]:  # noqa: S608
        return None
    by: dict[str, int] = {}
    for x in nights:
        for s in journal.setups(con, x):
            by[s[2]] = by.get(s[2], 0) + 1
    top = " · ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:3]) or "no setups at all"
    return f"no trades {n} nights: vetoed most {top} (nothing loosened)"


def push_text(lines: Sequence[str], link: str) -> str:
    """The morning push: report link + 3 lines."""
    return "\n".join([link, *lines[:3]])


@dataclass(frozen=True)
class Morning:
    numbers: journal.Numbers
    review: list[str]
    tip: str
    report: list[str]
    scorecard: list[str]
    files: list[Path]


def run(con: sqlite3.Connection, candles: review.Candles, night: str, cfg: Config, now: datetime, *,
        out_dir: Path, weights: dict[str, float]) -> Morning:
    """The whole morning job: journal numbers, scorecard, drift, review (suggestion saved, never applied), daily
    files, the morning report .md, gzip of old journals, Sunday's weekly summary."""
    r = review.ReviewRules.from_config(cfg)
    outcomes = review.Outcomes(candles, r)
    trades, skips = journal.trades(con, night, over=r.over), journal.setups(con, night)
    nums = journal.numbers(trades, skips, journal.equity_start(con, night))
    end = now
    card = review.scorecard(con, outcomes, end - timedelta(hours=cfg.get("journal.night_window_h")), end, r)
    long = review.scorecard(con, outcomes, end - timedelta(days=r.days), end, r)
    short = review.scorecard(con, outcomes, end - timedelta(days=r.drift_days), end, r)
    miss = review.missed(skips, outcomes)
    lines, tip = review.review(trades, skips, miss, long, review.drift(short, long, r), weights=weights, r=r)
    review.save_suggestion(con, night, now, tip)
    files = journal.write_files(con, night, out_dir, nums=nums, ts=trades, review=lines)
    report = build(con, night, trades=trades, skips=skips, miss=miss, card=long, tip=tip, tz=r.tz,
                   alarm=no_trade_alarm(con, night, cfg.get("done.no_trade_nights_alarm")))
    md = out_dir / f"{night}-morning.md"
    md.write_text("```\n" + "\n".join(report) + "\n```\n")
    files.append(md)
    journal.compress_old(out_dir, now, cfg.get("journal.compress_after_days"))
    if to_local(now, r.tz).weekday() == 6:
        week = [t for k in range(7) for t in journal.trades(con, (datetime.fromisoformat(night) - timedelta(days=k))
                                                            .date().isoformat(), over=r.over)]
        lessons = [x for x in lines if x.startswith(("Suggestion", "Drift", "Missed"))]
        wk = out_dir / f"{night}-week.md"
        wk.write_text("\n".join(review.weekly(week, lessons, r)) + "\n")
        files.append(wk)
    return Morning(nums, lines, tip, report, review.scorecard_lines(card, long, r.days), files)
