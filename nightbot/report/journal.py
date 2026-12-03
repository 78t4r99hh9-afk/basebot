"""Step 16: the journal. The desk writes down everything it did and everything it chose not to do.

Daily files in journal/ (plain text, open them without the bot; never deleted, gzipped after 90 days):
  <night>.md   human-readable night story      <night>.csv  every trade, one row each
  <night>.json everything, for replays (votes only when they changed: they repeat every 5 s)
PnL comes from core.pnl, the one formula, over the real orders of each position.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.pnl import pnl, r_multiple


@dataclass(frozen=True)
class Trade:
    pid: str
    coin: str
    opened: datetime
    closed: datetime
    entry: float
    qty: float
    pnl_usd: float
    r: float
    fees: float
    risk_usd: float
    reason: str
    regime: str
    yes: tuple[str, ...]            # agents that said yes at the entry decision


def entry_order_id(pid: str, night: str, coin: str) -> str:
    """Position ids are night-coin-<entry order id> (exec.Executor.protect)."""
    return pid[len(f"{night}-{coin}-"):]


def trades(con: sqlite3.Connection, night: str, *, over: float) -> list[Trade]:
    """Closed positions of a night, PnL from their real fills: the entry order, and the sells while it was open."""
    rows = con.execute("SELECT id, coin, entry, opened, closed, exit_why, risk_usd FROM positions WHERE night=? AND "
                       "closed IS NOT NULL ORDER BY opened", (night,)).fetchall()
    out = []
    for pid, coin, entry, opened, closed, why, risk_usd in rows:
        buy = con.execute("SELECT filled, avg_px, fee_usd FROM orders WHERE id=?",
                          (entry_order_id(pid, night, coin),)).fetchone() or (0.0, entry, 0.0)
        sells = con.execute("SELECT filled, avg_px, fee_usd FROM orders WHERE coin=? AND side='sell' AND filled>0 AND "
                            "ts>=? AND ts<=? ORDER BY ts", (coin, opened, closed)).fetchall()
        fees = float(buy[2] or 0) + sum(float(f or 0) for _, _, f in sells)
        p = pnl([(float(buy[0]), float(buy[1]))], [(float(q), float(px)) for q, px, _ in sells], fees)
        dec = con.execute("SELECT ts FROM decisions WHERE night=? AND coin=? AND action='BUY' AND ts<=? ORDER BY ts "
                          "DESC LIMIT 1", (night, coin, opened)).fetchone()
        yes: tuple[str, ...] = ()
        regime = ""
        if dec:
            got = con.execute("SELECT agent, score, regime FROM votes WHERE night=? AND coin=? AND ts=?",
                              (night, coin, dec[0])).fetchall()
            yes = tuple(sorted(a for a, s, _ in got if s > over and not a.startswith("09")))
            regime = got[0][2] if got else ""
        out.append(Trade(pid, coin, datetime.fromisoformat(opened), datetime.fromisoformat(closed), entry,
                         float(buy[0]), round(p, 2), round(r_multiple(p, float(risk_usd or 0)), 2), round(fees, 2),
                         float(risk_usd or 0), why or "", regime, yes))
    return out


def stopper(why: str) -> str:
    """Who stopped a SKIP, from the Chief's own words."""
    head = why.split(":", maxsplit=1)[0]
    if head.endswith(" veto"):
        return head[:-len(" veto")]
    if head.startswith("missing vote"):
        return "missing vote"
    if head.startswith("skipped"):
        return "cooldown"
    if head.startswith("watched"):
        return "watch timed out"
    if ", lowest " in why:
        return why.split(", lowest ")[1].split(maxsplit=1)[0].rstrip(":")
    return head or "?"


def setups(con: sqlite3.Connection, night: str) -> list[tuple[datetime, str, str, str]]:
    """SKIPs of a live chart setup, one per coin per 15 min: (ts, coin, stopped by, the Chief's why)."""
    rows = con.execute("SELECT d.ts, d.coin, d.why FROM decisions d JOIN votes v ON v.night=d.night AND v.ts=d.ts AND "
                       "v.coin=d.coin AND v.agent LIKE '04%' WHERE d.night=? AND d.action='SKIP' AND v.levels LIKE "
                       "'%\"grade\": \"%' ORDER BY d.ts", (night,)).fetchall()
    out: list[tuple[datetime, str, str, str]] = []
    last: dict[str, datetime] = {}
    for ts, coin, why in rows:
        t = datetime.fromisoformat(ts)
        if coin in last and t - last[coin] < timedelta(minutes=15):
            continue
        last[coin] = t
        out.append((t, coin, stopper(why), why))
    return out


@dataclass(frozen=True)
class Numbers:
    trades: int
    wins: int
    losses: int
    net_usd: float
    net_pct: float
    total_r: float
    avg_win_r: float
    avg_loss_r: float
    best: str
    worst: str
    skips: int
    skips_by: tuple[tuple[str, int], ...]
    max_open_risk_pct: float

    def lines(self) -> list[str]:
        by = ", ".join(f"{k} {n}" for k, n in self.skips_by)
        return [f"trades        {self.trades} ({self.wins} win, {self.losses} loss)",
                f"net PnL       {money(self.net_usd)} ({self.net_pct:+.1f}%)",
                f"total R       {self.total_r:+.1f} R",
                f"avg win/loss  {self.avg_win_r:+.2f} R / {self.avg_loss_r:+.2f} R",
                f"best / worst  {self.best} / {self.worst}",
                f"skips         {self.skips}" + (f" ({by})" if by else ""),
                f"max open risk {self.max_open_risk_pct:.1f}%"]


def money(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


def numbers(ts: Sequence[Trade], skipped: Sequence[tuple[datetime, str, str, str]], equity_start: float) -> Numbers:
    wins, losses = [t for t in ts if t.pnl_usd > 0], [t for t in ts if t.pnl_usd <= 0]
    net = sum(t.pnl_usd for t in ts)
    best = max(ts, key=lambda t: t.r, default=None)
    worst = min(ts, key=lambda t: t.r, default=None)
    return Numbers(len(ts), len(wins), len(losses), round(net, 2), net / equity_start * 100 if equity_start else 0.0,
                   round(sum(t.r for t in ts), 2), avg([t.r for t in wins]), avg([t.r for t in losses]),
                   f"{best.coin} {best.r:+.2f} R" if best else "-", f"{worst.coin} {worst.r:+.2f} R" if worst else "-",
                   len(skipped), tuple(Counter(s[2] for s in skipped).most_common()),
                   max_open_risk(ts) / equity_start * 100 if equity_start else 0.0)


def avg(xs: Sequence[float]) -> float:
    return round(sum(xs) / len(xs), 2) if xs else 0.0


def max_open_risk(ts: Sequence[Trade]) -> float:
    """The most risk (at entry) that was open at the same moment."""
    events = sorted([(t.opened, t.risk_usd) for t in ts] + [(t.closed, -t.risk_usd) for t in ts],
                    key=lambda e: (e[0], e[1]))
    now = top = 0.0
    for _, d in events:
        now += d
        top = max(top, now)
    return top


def equity_start(con: sqlite3.Connection, night: str) -> float:
    row = con.execute("SELECT text FROM journal WHERE night=? AND kind='start' ORDER BY ts LIMIT 1",
                      (night,)).fetchone()
    return float(json.loads(row[0]).get("equity", 0.0)) if row else 0.0


# ---------- files ----------

def story(con: sqlite3.Connection, night: str, nums: Numbers, ts: Sequence[Trade], review: Sequence[str]) -> str:
    events = con.execute("SELECT ts, kind, text FROM journal WHERE night=? ORDER BY ts", (night,)).fetchall()
    out = [f"# Night {night}", "", "## The numbers", "", *[f"    {x}" for x in nums.lines()], "", "## Trades", ""]
    out += [f"- {t.coin}: {money(t.pnl_usd)} ({t.r:+.2f} R), {t.reason}, said yes: {', '.join(t.yes) or '-'}"
            for t in ts] or ["- none"]
    out += ["", "## Self-review", "", *[f"- {x}" for x in review], "", "## What happened", ""]
    out += [f"- {ts_[11:19]} {kind}: {text[:200]}" for ts_, kind, text in events] or ["- nothing written"]
    return "\n".join(out) + "\n"


def trades_csv(ts: Sequence[Trade]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "coin", "opened", "closed", "entry", "qty", "pnl_usd", "r", "fees", "risk_usd", "reason",
                "regime", "yes"])
    for t in ts:
        w.writerow([t.pid, t.coin, t.opened.isoformat(), t.closed.isoformat(), t.entry, t.qty, t.pnl_usd, t.r,
                    t.fees, t.risk_usd, t.reason, t.regime, " ".join(t.yes)])
    return buf.getvalue()


def everything(con: sqlite3.Connection, night: str) -> dict[str, Any]:
    """All rows of the night, for replays. Votes: only the ones that changed (score or veto) per coin and agent."""
    def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
        cur = con.execute(sql, args)
        names = [c[0] for c in cur.description]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    votes: list[dict[str, Any]] = []
    last: dict[tuple[str, str], tuple[Any, Any]] = {}
    for v in rows("SELECT * FROM votes WHERE night=? ORDER BY ts", night):
        key, val = (v["coin"], v["agent"]), (v["score"], v["veto"])
        if last.get(key) != val:
            votes.append(v)
            last[key] = val
    opened = rows("SELECT * FROM positions WHERE night=?", night)
    return {"night": night, "decisions": rows("SELECT * FROM decisions WHERE night=? ORDER BY ts", night),
            "votes_changed": votes, "positions": opened,
            "orders": rows("SELECT * FROM orders WHERE id LIKE ? ORDER BY ts", f"n{night.replace('-', '')[-4:]}-%"),
            "journal": rows("SELECT * FROM journal WHERE night=? ORDER BY ts", night)}


def write_files(con: sqlite3.Connection, night: str, out_dir: Path, *, nums: Numbers, ts: Sequence[Trade],
                review: Sequence[str]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, cs, js = (out_dir / f"{night}.{ext}" for ext in ("md", "csv", "json"))
    md.write_text(story(con, night, nums, ts, review))
    cs.write_text(trades_csv(ts))
    js.write_text(json.dumps({**everything(con, night), "numbers": asdict(nums), "review": list(review)},
                             default=str, indent=1))
    return [md, cs, js]


def compress_old(out_dir: Path, today: datetime, days: int) -> list[Path]:
    """Never delete a journal: files older than `days` become .gz (same text, smaller)."""
    done = []
    for f in sorted(out_dir.glob("*.*")):
        if f.suffix == ".gz":
            continue
        try:
            night = datetime.fromisoformat(f.stem).replace(tzinfo=today.tzinfo)
        except ValueError:
            continue
        if today - night > timedelta(days=days):
            gz = f.with_name(f.name + ".gz")
            with f.open("rb") as src, gzip.open(gz, "wb") as dst:
                shutil.copyfileobj(src, dst)
            f.unlink()
            done.append(gz)
    return done
