"""SQLite in WAL mode (page 3). Every row has a UTC timestamp; most rows also name their source."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.clock import require_utc

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (coin TEXT, tf TEXT, ts TEXT, o REAL, h REAL, l REAL, c REAL, v REAL,
    source TEXT, PRIMARY KEY (coin, tf, ts));
CREATE TABLE IF NOT EXISTS book (coin TEXT, ts TEXT, bid REAL, ask REAL, depth_bid REAL, depth_ask REAL,
    spread_pct REAL, source TEXT);
CREATE TABLE IF NOT EXISTS deriv (coin TEXT, ts TEXT, funding REAL, oi REAL, oi_chg REAL, source TEXT);
CREATE TABLE IF NOT EXISTS whales (coin TEXT, ts TEXT, side TEXT, usd REAL, wallet TEXT, source TEXT,
    trade_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS votes (night TEXT, ts TEXT, coin TEXT, agent TEXT, score REAL, veto INTEGER,
    reasons TEXT, ms REAL, regime TEXT, config_hash TEXT);
CREATE TABLE IF NOT EXISTS decisions (night TEXT, ts TEXT, coin TEXT, action TEXT, wscore REAL,
    why TEXT, size_usd REAL, config_hash TEXT);
CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, ts TEXT, coin TEXT, side TEXT, qty REAL, px REAL,
    status TEXT, mode TEXT);
CREATE TABLE IF NOT EXISTS positions (id TEXT PRIMARY KEY, coin TEXT, entry REAL, qty REAL, stop REAL,
    tp1 REAL, tp2 REAL, trail REAL, opened TEXT, closed TEXT);
CREATE TABLE IF NOT EXISTS journal (night TEXT, ts TEXT, kind TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS health (ts TEXT, ws_connected INTEGER, tick_age_s TEXT, db_bytes INTEGER,
    loop_lag_ms REAL, cpu_pct REAL, ram_mb REAL);
CREATE TABLE IF NOT EXISTS symbols (coin TEXT PRIMARY KEY, product TEXT, price_step REAL, qty_step REAL,
    min_qty REAL, min_usd REAL, status TEXT, listed TEXT, refreshed TEXT);
CREATE TABLE IF NOT EXISTS backfill (coin TEXT PRIMARY KEY, done_until TEXT);
CREATE TABLE IF NOT EXISTS false_breaks (coin TEXT, ts TEXT, level REAL, decided TEXT, PRIMARY KEY (coin, ts));
CREATE TABLE IF NOT EXISTS posts (source TEXT, post_id TEXT, coin TEXT, ts TEXT, account TEXT, text TEXT,
    tone REAL, kind TEXT, official INTEGER, scheduled TEXT, PRIMARY KEY (source, post_id, coin));
CREATE INDEX IF NOT EXISTS posts_coin_ts ON posts (coin, ts);
CREATE INDEX IF NOT EXISTS book_coin_ts ON book (coin, ts);
CREATE INDEX IF NOT EXISTS votes_night_coin_ts ON votes (night, coin, ts);
CREATE INDEX IF NOT EXISTS votes_ts ON votes (ts);
CREATE INDEX IF NOT EXISTS decisions_night_ts ON decisions (night, ts);
"""

TABLES = ("candles", "book", "deriv", "whales", "votes", "decisions", "orders", "positions", "journal",
          "health", "symbols", "backfill", "false_breaks", "posts")


def iso(ts: datetime) -> str:
    """The only way a timestamp enters the db: aware, UTC, ISO 8601."""
    return require_utc(ts).isoformat()


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (and create) the db in WAL mode."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    migrate(con)
    return con


MIGRATIONS = {"whales": (("kind", "TEXT"), ("px", "REAL")), "votes": (("levels", "TEXT"),),
              "decisions": (("vetoes", "TEXT"), ("votes", "TEXT")),
              "orders": (("kind", "TEXT"), ("filled", "REAL"), ("avg_px", "REAL"), ("fee_usd", "REAL"),
                         ("slip_pct", "REAL"), ("why", "TEXT"), ("exchange_id", "TEXT")),
              "positions": (("stop_id", "TEXT"), ("fees_usd", "REAL"), ("night", "TEXT"), ("atr", "REAL"),
                            ("exit_px", "REAL"), ("exit_why", "TEXT"), ("pnl_usd", "REAL"),
                            ("risk_usd", "REAL"))}


def migrate(con: sqlite3.Connection) -> None:
    """Add columns that later steps need to tables created by earlier ones. Never drops anything."""
    for table, cols in MIGRATIONS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for name, typ in cols:
            if name not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")


def insert_whale(con: sqlite3.Connection, row: Mapping[str, Any]) -> bool:
    """One whale event. The same trade id twice is stored once. Returns True if it was new."""
    cur = con.execute("INSERT OR IGNORE INTO whales (coin, ts, side, usd, wallet, source, trade_id, kind, px) "
                      "VALUES (?,?,?,?,?,?,?,?,?)",
                      (row["coin"], iso(row["ts"]), row["side"], row["usd"], row.get("wallet"), row["source"],
                       row["trade_id"], row["kind"], row["px"]))
    return cur.rowcount == 1


def upsert_candles(con: sqlite3.Connection, rows: Iterable[Mapping[str, Any]]) -> int:
    """Insert or replace candles. Same input twice gives the same rows."""
    data = [(r["coin"], r["tf"], iso(r["ts"]), r["o"], r["h"], r["l"], r["c"], r["v"], r["source"])
            for r in rows]
    con.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", data)
    return len(data)


def insert_book(con: sqlite3.Connection, row: Mapping[str, Any]) -> None:
    con.execute("INSERT INTO book VALUES (?,?,?,?,?,?,?,?)",
                (row["coin"], iso(row["ts"]), row["bid"], row["ask"], row["depth_bid"], row["depth_ask"],
                 row["spread_pct"], row["source"]))


def insert_health(con: sqlite3.Connection, row: Mapping[str, Any]) -> None:
    con.execute("INSERT INTO health VALUES (?,?,?,?,?,?,?)",
                (iso(row["ts"]), int(row["ws_connected"]), json.dumps(row["tick_age_s"], sort_keys=True),
                 row["db_bytes"], row["loop_lag_ms"], row["cpu_pct"], row["ram_mb"]))


def upsert_symbol(con: sqlite3.Connection, row: Mapping[str, Any]) -> None:
    con.execute("INSERT OR REPLACE INTO symbols VALUES (?,?,?,?,?,?,?,?,?)",
                (row["coin"], row["product"], row["price_step"], row["qty_step"], row["min_qty"],
                 row["min_usd"], row["status"], row["listed"], iso(row["refreshed"])))


def backfill_mark(con: sqlite3.Connection, coin: str, until: datetime) -> None:
    con.execute("INSERT OR REPLACE INTO backfill VALUES (?,?)", (coin, iso(until)))


def backfill_done_until(con: sqlite3.Connection, coin: str) -> datetime | None:
    row = con.execute("SELECT done_until FROM backfill WHERE coin=?", (coin,)).fetchone()
    return datetime.fromisoformat(row[0]) if row else None


def counts(con: sqlite3.Connection) -> dict[str, int]:
    """Row count per table."""
    return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}  # noqa: S608


def size_bytes(con: sqlite3.Connection) -> int:
    pages = con.execute("PRAGMA page_count").fetchone()[0]
    page = con.execute("PRAGMA page_size").fetchone()[0]
    return int(pages * page)


def prune(con: sqlite3.Connection, now: datetime, keep_days: Mapping[str, int]) -> int:
    """Delete candles older than their keep window, e.g. {"1m": 30, "5m": 180}. Votes never pruned."""
    removed = 0
    for tf, days in keep_days.items():
        cutoff = iso(now - timedelta(days=days))
        removed += con.execute("DELETE FROM candles WHERE tf=? AND ts<?", (tf, cutoff)).rowcount
    return removed


def vacuum(con: sqlite3.Connection) -> None:
    con.execute("VACUUM")
