"""Going live (page 19): a ladder of nights with gates, small size first, autonomy that only the owner raises.

    Replay 60 nights (no size) -> Dry run 10 real nights (no size) -> Live small 10 nights x0.25 -> Live half
    10 nights x0.5 -> Live full x1.0 after the owner says so.

Each stage needs its gate (all must pass). A failed gate means back one stage, not a retry tomorrow. A gate can't
be skipped because a night "looked good": only numbers move a stage. The desk never sets MODE=LIVE, never raises
the stage or the autonomy level, and never reads a key back.
"""

from __future__ import annotations

import re
import sqlite3
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from core.config import Config

SECRET_KEYS = ("API_KEY", "API_SECRET", "TELEGRAM_TOKEN", "WEB_PASSWORD")


@dataclass(frozen=True)
class Line:
    name: str
    ok: bool | None          # None = only the owner can say (or not testable yet)
    detail: str

    def text(self) -> str:
        mark = {True: "YES", False: "NO ", None: " ? "}[self.ok]
        return f"[{mark}] {self.name}: {self.detail}"


# ---------- autonomy (the desk obeys; it never raises one) ----------

def autonomy_refuses(level: int, entries_tonight: int, *, first_live_night: bool, cfg: Config) -> str | None:
    """In LIVE: level 0 only logs and pushes ideas; 1 needs the owner's confirm in Telegram (not built yet: no
    entry); 2 trades alone, max 2 entries a night; 3 trades alone inside every limit. First live night: max 2."""
    if level <= 0:
        return "autonomy level 0: ideas only, no orders"
    if level == 1:
        return f"autonomy level 1: needs your confirm in Telegram within {cfg.get('live.level1_confirm_s')} s"
    cap = cfg.get("live.level2_max_entries") if level == 2 else None  # noqa: PLR2004
    if first_live_night:
        first = cfg.get("live.first_live_max_entries")
        cap = first if cap is None else min(cap, first)
    if cap is not None and entries_tonight >= cap:
        return f"max {cap} entries tonight reached (level {level}{', first live night' if first_live_night else ''})"
    return None


def stage_mult(stage: str, cfg: Config) -> float:
    return float(cfg.get(f"live.stages.{stage}.size_mult"))


def entries_tonight(con: sqlite3.Connection, night: str) -> int:
    """Entries sent tonight (buy orders that got any fill), from the orders table so a restart doesn't reset it."""
    tag = f"n{night.replace('-', '')[-4:]}-%"
    return int(con.execute("SELECT COUNT(*) FROM orders WHERE side='buy' AND filled>0 AND id LIKE ?",
                           (tag,)).fetchone()[0])


def live_allow(con: sqlite3.Connection, cfg: Config, *, night: Callable[[], str], stage: str, level: int,
               first_live_night: bool) -> Callable[[str, datetime], str | None]:
    """The Executor's allow hook in LIVE: the stage's size multiplier 0 means no orders; then the autonomy level."""
    def allow(coin: str, now: datetime) -> str | None:
        if stage_mult(stage, cfg) <= 0:
            return f"stage {stage}: size x0, no live orders"
        return autonomy_refuses(level, entries_tonight(con, night()), first_live_night=first_live_night, cfg=cfg)
    return allow


# ---------- the checklist (all yes, shown as a list) ----------

def env_in_git(root: Path) -> Line:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", ".env"], cwd=root, capture_output=True,
                             check=False).returncode == 0
    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=root, check=False).returncode == 0
    ok = ignored and not tracked
    return Line(".env not in git", ok, "ignored and never committed" if ok else "TRACKED or not ignored: fix now")


def secrets_in(texts: Sequence[tuple[str, str]], values: Sequence[str]) -> list[str]:
    """Which of the (name, text) pairs contain any secret value. Never returns or prints the value itself."""
    vals = [v for v in values if len(v) >= 6]  # noqa: PLR2004 - a short value would match by accident
    return [name for name, text in texts if any(v in text for v in vals)]


def log_texts(log_dir: Path, limit_bytes: int = 50_000_000) -> list[tuple[str, str]]:
    out = []
    for f in sorted(log_dir.glob("*.log*")):
        try:
            out.append((f.name, f.read_bytes()[-limit_bytes:].decode("utf-8", "replace")))
        except OSError:
            continue
    return out


def no_stop_orders(con: sqlite3.Connection) -> list[str]:
    """Positions whose protective stop was never placed on the exchange (or was rejected and not closed)."""
    bad = []
    for pid, sid, closed, why in con.execute("SELECT id, stop_id, closed, exit_why FROM positions"):
        row = con.execute("SELECT status FROM orders WHERE id=?", (sid,)).fetchone() if sid else None
        if row is None or (row[0] == "rejected" and not (closed and "stop rejected" in (why or ""))):
            bad.append(pid)
    return bad


def mismatches(log_dir: Path) -> int:
    return sum(len(re.findall(r"RECONCILE MISMATCH", t)) for _, t in log_texts(log_dir))


def sleep_gaps(con: sqlite3.Connection, since: datetime, gap: timedelta) -> list[str]:
    """Health rows are written every few seconds while the desk runs: a gap means the machine slept or the desk
    was down."""
    ts = [datetime.fromisoformat(t) for (t,) in con.execute("SELECT ts FROM health WHERE ts>=? ORDER BY ts",
                                                             (since.isoformat(),))]
    return [f"{a:%m-%d %H:%M}-{b:%H:%M} UTC" for a, b in zip(ts, ts[1:], strict=False) if b - a > gap]


# ---------- gates ----------

@dataclass(frozen=True)
class Gate:
    name: str
    ok: bool | None
    detail: str

    def text(self) -> str:
        return f"[{ {True: 'PASS', False: 'FAIL', None: ' n/a'}[self.ok]}] {self.name}: {self.detail}"


def gates(*, net_r: float, max_dd: float, mismatches_n: int, no_stop: Sequence[str], fill_gap_pct: float | None,
          tested: dict[str, datetime | None], now: datetime, cfg: Config) -> list[Gate]:
    week = timedelta(days=7)
    stale = [k for k, t in tested.items() if t is None or now - t > week]
    fill = cfg.get("live.gate_fill_match_pct")
    return [Gate("net R after fees above 0", net_r > cfg.get("live.gate_min_net_r"), f"{net_r:+.2f} R"),
            Gate(f"max drawdown under {cfg.get('live.gate_max_dd_pct'):g}%", max_dd < cfg.get("live.gate_max_dd_pct"),
                 f"{max_dd:.2f}%"),
            Gate("zero reconcile mismatches left unexplained", mismatches_n == 0, f"{mismatches_n} in the logs"),
            Gate("zero orders without a protective stop", not no_stop, ", ".join(no_stop) or "none"),
            Gate(f"dry fills within {fill:g}% of what the replay predicted",
                 None if fill_gap_pct is None else fill_gap_pct <= fill,
                 "no dry fills yet" if fill_gap_pct is None else f"{fill_gap_pct:.3f}%"),
            Gate("watchdog and kill switch tested this week", not stale,
                 "tested " + ", ".join(f"{k} {t:%m-%d %H:%M}" for k, t in tested.items() if t) if not stale
                 else f"not tested in 7 days: {', '.join(stale)}")]
