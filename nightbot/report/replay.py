"""Step 18: the replay machine. `make replay N=60` runs the full desk over the last N nights with the replay clock
and the paper desk: same code, same config, same agents; only the clock and the broker differ. One night per
process (they don't share state), all rows merged into one replay db, then one report. A replay is history with
honest fills. It is not a promise: live nights have worse fills, surprises and outages.
"""

from __future__ import annotations

import random
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from agents.chart import load_bars
from core import db
from core.config import Config
from core.night import Calendar
from report import journal, review
from web import chart_card

TABLES = ("votes", "decisions", "orders", "positions", "journal")


def nights_back(last: str, n: int, skip: int = 0) -> list[str]:
    """N night ids ending `skip` nights before `last`, oldest first."""
    end = date.fromisoformat(last) - timedelta(days=skip)
    return [(end - timedelta(days=k)).isoformat() for k in range(n - 1, -1, -1)]


def one_night(args: tuple[str, str, str, str, float]) -> tuple[str, float, int, str]:
    """Worker: replay one night into its own db file. Returns (night, seconds, decisions, error)."""
    cfg_path, data_db, night, out, equity = args
    import main  # noqa: PLC0415
    from core import config  # noqa: PLC0415

    t0 = time.perf_counter()
    try:
        cfg = config.load(Path(cfg_path))
        con = sqlite3.connect(f"file:{data_db}?mode=ro", uri=True)
        jcon = db.connect(out)
        got = main.replay_night(cfg, con, night, equity, jcon)
        jcon.commit()
        jcon.close()
        return night, time.perf_counter() - t0, len(got), ""
    except Exception as err:  # noqa: BLE001 - one bad night is reported, never hidden
        return night, time.perf_counter() - t0, 0, f"{type(err).__name__}: {err}"


def run(cfg_path: Path, data_db: str, nights: Sequence[str], out_db: Path, *, equity: float, procs: int
        ) -> list[tuple[str, float, int, str]]:
    tmp = out_db.with_suffix("")
    tmp.mkdir(parents=True, exist_ok=True)
    jobs = [(str(cfg_path), data_db, n, str(tmp / f"{n}.db"), equity) for n in nights]
    for _, _, _, f, _ in jobs:
        Path(f).unlink(missing_ok=True)
    with ProcessPoolExecutor(procs) as pool:
        done = list(pool.map(one_night, jobs))
    out_db.unlink(missing_ok=True)
    con = db.connect(out_db)
    for night, _, n, err in done:
        if err or not n:
            continue
        con.execute("ATTACH DATABASE ? AS n", (str(tmp / f"{night}.db"),))
        for t in TABLES:
            con.execute(f"INSERT INTO {t} SELECT * FROM n.{t}")  # noqa: S608 - fixed table names
        con.commit()
        con.execute("DETACH DATABASE n")
    con.commit()
    con.close()
    for leftover in tmp.glob("*.db*"):
        leftover.unlink()
    tmp.rmdir()
    return done


# ---------- the report ----------

@dataclass(frozen=True)
class Summary:
    nights: int
    trades: int
    wins: int
    net_usd: float
    net_r: float
    avg_r: float
    max_dd_pct: float
    by_regime: dict[str, float]
    by_session: dict[str, float]
    by_agent: dict[str, float]
    skips: int
    skips_by: dict[str, int]
    missed: int

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades * 100 if self.trades else 0.0


def max_drawdown(ts: Sequence[journal.Trade], equity: float) -> float:
    eq = peak = equity
    worst = 0.0
    for t in sorted(ts, key=lambda t: t.closed):
        eq += t.pnl_usd
        peak = max(peak, eq)
        worst = max(worst, (peak - eq) / peak * 100 if peak else 0.0)
    return worst


def summarize(con: sqlite3.Connection, nights: Sequence[str], cal: Calendar, *, equity: float, over: float,
              missed: Callable[[Sequence[tuple[datetime, str, str, str]]], int]) -> tuple[Summary,
                                                                                         list[journal.Trade],
                                                                                         list[Any]]:
    ts: list[journal.Trade] = []
    skips: list[tuple[datetime, str, str, str]] = []
    for n in nights:
        ts += journal.trades(con, n, over=over)
        skips += journal.setups(con, n)
    by_regime: dict[str, float] = defaultdict(float)
    by_session: dict[str, float] = defaultdict(float)
    by_agent: dict[str, float] = defaultdict(float)
    for t in ts:
        by_regime[t.regime or "?"] += t.r
        by_session[cal.session(t.opened).name] += t.r
        for a in t.yes:
            by_agent[review.name(a)] += t.r
    stoppers: dict[str, int] = defaultdict(int)
    for s in skips:
        stoppers[s[2]] += 1
    net_r = round(sum(t.r for t in ts), 2)
    return (Summary(len(nights), len(ts), sum(t.pnl_usd > 0 for t in ts), round(sum(t.pnl_usd for t in ts), 2),
                    net_r, round(net_r / len(ts), 2) if ts else 0.0, round(max_drawdown(ts, equity), 2),
                    dict(by_regime), dict(by_session), dict(by_agent), len(skips), dict(stoppers), missed(skips)),
            ts, skips)


def lines(s: Summary, *, title: str) -> list[str]:
    def kv(d: dict[str, float]) -> str:
        return ", ".join(f"{k} {v:+.2f}" for k, v in sorted(d.items())) or "-"

    return [f"{title}: {s.nights} nights (a replay, not a result)",
            f"net R {s.net_r:+.2f} | net PnL after fees {'+' if s.net_usd >= 0 else '-'}${abs(s.net_usd):,.2f}",
            f"max drawdown {s.max_dd_pct:.2f}%",
            f"trades {s.trades} | win rate {s.win_rate:.0f}% | avg R {s.avg_r:+.2f}",
            f"R by regime: {kv(s.by_regime)}", f"R by session: {kv(s.by_session)}",
            f"R by agent that said yes: {kv(s.by_agent)}",
            f"skips {s.skips} ({', '.join(f'{k} {v}' for k, v in sorted(s.skips_by.items(), key=lambda kv: -kv[1]))})"
            f" | {s.missed} of them went +1 ATR before -1 ATR"]


def samples(con: sqlite3.Connection, data: sqlite3.Connection, ts: Sequence[journal.Trade], *,
            miss: Sequence[review.Missed], skips: Sequence[tuple[datetime, str, str, str]], out_dir: Path,
            seed: str) -> list[Path]:
    """5 chart images: best trade, worst trade, best skip, worst skip, one random (seeded by the config hash)."""
    picks: list[tuple[str, str, datetime, str]] = []
    if ts:
        best, worst = max(ts, key=lambda t: t.r), min(ts, key=lambda t: t.r)
        picks += [("best-trade", best.coin, best.opened, f"{best.r:+.2f} R {best.reason}"),
                  ("worst-trade", worst.coin, worst.opened, f"{worst.r:+.2f} R {worst.reason}")]
    if miss:
        picks.append(("best-skip", miss[0].coin, miss[0].ts, f"+{miss[0].best_atr:.1f} ATR first; {miss[0].why}"))
    right = {(m.coin, m.ts) for m in miss}
    wrong = [s for s in skips if (s[1], s[0]) not in right]
    if wrong:
        w = wrong[0]
        picks.append(("worst-skip", w[1], w[0], f"skipped, went -1 ATR first (or nowhere); {w[3]}"))
    pool = [(t.coin, t.opened, f"{t.r:+.2f} R") for t in ts] + [(s[1], s[0], s[3]) for s in skips]
    if pool:
        c, at, why = random.Random(seed).choice(pool)
        picks.append(("random", c, at, why))
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name, coin, at, why in picks:
        bars = load_bars(data, coin, "15m", at - timedelta(hours=6), at + timedelta(hours=3))
        fills = [chart_card.Fill(datetime.fromisoformat(t), "B" if s == "buy" else "S", px) for t, s, px in con.execute(
            "SELECT ts, side, avg_px FROM orders WHERE coin=? AND ts>=? AND ts<=?",
            (coin, db.iso(at - timedelta(hours=1)), db.iso(at + timedelta(hours=3))))]
        f = out_dir / f"{name}-{coin}-{at:%m%d-%H%M}.svg"
        f.write_text(chart_card.svg(chart_card.Card(f"{name}: {coin} {at:%Y-%m-%d %H:%M} UTC", why[:110], bars,
                                                    marked=next((b.ts for b in bars if b.ts <= at), None),
                                                    fills=fills)))
        files.append(f)
    return files


def split(nights: Sequence[str], span: Sequence[int]) -> list[str]:
    """Nights a..b (1-based, oldest first): tune on 1-40, check on 41-60."""
    return list(nights[span[0] - 1:span[1]])


def verdict(base: Summary, test: Summary, cfg: Config) -> str:
    """A change wins only if net R is better AND max drawdown isn't worse by more than change_max_dd_worse_pct."""
    worse = cfg.get("report.change_max_dd_worse_pct")
    dd_ok = test.max_dd_pct <= base.max_dd_pct * (1 + worse / 100) + 1e-9
    if test.net_r > base.net_r and dd_ok:
        return "the change WINS on the check nights (you decide; nothing is merged)"
    why = []
    if test.net_r <= base.net_r:
        why.append(f"net R {test.net_r:+.2f} is not better than {base.net_r:+.2f}")
    if not dd_ok:
        why.append(f"max drawdown {test.max_dd_pct:.2f}% is over {worse:g}% worse than {base.max_dd_pct:.2f}%")
    return "the change LOSES: " + "; ".join(why)


def overfit(base: Summary, test: Summary, cfg: Config) -> list[str]:
    """A change that only helps in 1 regime or 1 session: flag it."""
    flags = []
    for what, b, t in (("regime", base.by_regime, test.by_regime), ("session", base.by_session, test.by_session)):
        better = [k for k in set(b) | set(t) if t.get(k, 0) > b.get(k, 0) + 1e-9]
        if 0 < len(better) <= cfg.get("report.overfit_min_regimes") and len(set(b) | set(t)) > 1:
            flags.append(f"OVERFIT? it only helps in one {what}: {better[0]}")
    return flags


def week_changes_ok(log: Sequence[datetime], now: datetime, cfg: Config) -> str | None:
    """More than 3 rule changes in a week: refuse the fourth (the caller pushes why)."""
    recent = [t for t in log if now - t < timedelta(days=7)]
    cap = cfg.get("report.max_rule_changes_week")
    if len(recent) >= cap:
        return f"refused: {len(recent)} rule changes in the last 7 days already (max {cap})"
    return None


@dataclass(frozen=True)
class Result:
    summary: Summary
    tune: Summary
    check: Summary
    md: list[str]
    db_path: Path
    slow: list[str]
    failed: list[str]
    seconds: float


def full(cfg: Config, cfg_path: Path, data_db: str, nights: Sequence[str], out_dir: Path, *, equity: float,
         procs: int, label: str, today: str) -> Result:
    """Replay the nights, then the report (summary, tune/check split, samples) and replays/DATE-HASH.md."""
    t0 = time.perf_counter()
    stamp = f"{today}-{cfg.hash}"
    out_db = out_dir / f"{stamp}-{label}.db"
    done = run(cfg_path, data_db, nights, out_db, equity=equity, procs=procs)
    seconds = time.perf_counter() - t0
    limit = cfg.get("report.replay_night_max_s")
    slow = [f"{n} {s:.1f} s" for n, s, _, _ in done if s > limit]
    failed = [f"{n}: {err or 'no candles that night'}" for n, _, k, err in done if err or not k]
    ok = [n for n, _, k, err in done if k and not err]
    con, data = db.connect(out_db), sqlite3.connect(f"file:{data_db}?mode=ro", uri=True)
    r = review.ReviewRules.from_config(cfg)
    outcomes = review.Outcomes(lambda c, tf, a, b: load_bars(data, c, tf, a, b), r)
    cal = Calendar.from_config(cfg)

    def missed(skips: Sequence[tuple[datetime, str, str, str]]) -> int:
        return len(review.missed(skips, outcomes))

    s, ts, skips = summarize(con, ok, cal, equity=equity, over=r.over, missed=missed)
    tune = summarize(con, [n for n in split(nights, cfg.get("report.tune_nights")) if n in ok], cal, equity=equity,
                     over=r.over, missed=missed)[0]
    check = summarize(con, [n for n in split(nights, cfg.get("report.check_nights")) if n in ok], cal,
                      equity=equity, over=r.over, missed=missed)[0]
    pics = samples(con, data, ts, miss=review.missed(skips, outcomes), skips=skips, out_dir=out_dir / stamp,
                   seed=cfg.hash)
    md = [f"# Replay {stamp} ({label})", "", f"config hash {cfg.hash} ({cfg_path.name}) · nights {nights[0]} .. "
          f"{nights[-1]} · {len(ok)} replayed · {seconds / 60:.1f} min on {procs} processes", "",
          "A replay is history with honest fills. It is not a promise: live nights have worse fills, surprises and "
          "outages.", "", "```", *lines(s, title="ALL"), "", *lines(tune, title="TUNE nights"), "",
          *lines(check, title="CHECK nights"), "```", "",
          "Samples: " + ", ".join(p.name for p in pics), ""]
    if slow:
        md.append(f"Over {limit} s a night: {', '.join(slow)}")
    if failed:
        md.append(f"Not replayed: {'; '.join(failed)}")
    (out_dir / f"{stamp}-{label}.md").write_text("\n".join(md) + "\n")
    con.close()
    data.close()
    return Result(s, tune, check, md, out_db, slow, failed, seconds)
