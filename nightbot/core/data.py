"""Public market data (page 3): exchange access, symbols, 1m candles from trades, guards, backfill.

Bad data is worse than no data, so this layer is allowed to say "not tonight": it drops bad ticks,
marks coins stale and never fills a missing candle with a guess.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import structlog

from core import db
from core.clock import Clock, from_ms, require_utc

log = structlog.get_logger(agent="data")

TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


# ---------- exchange ----------

def make_exchange(name: str, rps: float) -> Any:
    """Async ccxt (pro) exchange, public data only. Uses HTTPS_PROXY if the machine sets one."""
    from ccxt import pro  # noqa: PLC0415 - heavy import, only when the desk talks to the exchange

    opts: dict[str, Any] = {"enableRateLimit": True, "rateLimit": 1000 / rps}
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        opts.update(httpsProxy=proxy, wssProxy=proxy)
    return getattr(pro, name)(opts)


def symbol(coin: str, quote: str) -> str:
    return f"{coin}/{quote}"


def coin_of(market: Mapping[str, Any], symbol_map: Mapping[str, str]) -> str:
    """One coin name everywhere: exchange base symbol, upper case, mapped if config says so."""
    base = str(market["base"]).upper()
    return symbol_map.get(base, base)


def symbol_row(coin: str, market: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    """Precision and minimums come from the exchange (refreshed daily), never typed by hand."""
    info = market.get("info", {})
    return {
        "coin": coin, "product": market["id"],
        "price_step": market["precision"]["price"], "qty_step": market["precision"]["amount"],
        "min_qty": market["limits"]["amount"]["min"], "min_usd": market["limits"]["cost"]["min"],
        "status": info.get("status", "unknown"), "listed": info.get("new_at"), "refreshed": now,
    }


# ---------- candles ----------

def bucket_start(ts: datetime, tf: str) -> datetime:
    ts = require_utc(ts)
    minutes = TF_MIN[tf]
    floored = ts.replace(second=0, microsecond=0)
    return floored - timedelta(minutes=(floored.hour * 60 + floored.minute) % minutes)


@dataclass
class CandleBuilder:
    """Builds closed 1m candles from trades. The minute it starts in is dropped (it would be partial)."""

    coin: str
    source: str
    cur: dict[str, Any] | None = None
    skip_until: datetime | None = None

    def add(self, ts: datetime, px: float, qty: float) -> list[dict[str, Any]]:
        minute = bucket_start(ts, "1m")
        if self.skip_until is None:
            self.skip_until = minute + timedelta(minutes=1)
        if minute < self.skip_until or (self.cur and minute < self.cur["ts"]):
            return []
        closed = self._close_if(minute)
        if self.cur is None:
            self.cur = {"coin": self.coin, "tf": "1m", "ts": minute, "o": px, "h": px, "l": px, "c": px,
                        "v": 0.0, "source": self.source}
        c = self.cur
        c["h"], c["l"], c["c"], c["v"] = max(c["h"], px), min(c["l"], px), px, c["v"] + qty
        return closed

    def flush(self, now: datetime, grace_s: float) -> list[dict[str, Any]]:
        """Close the current minute once it is over (plus a grace for late trades)."""
        if self.cur and now >= self.cur["ts"] + timedelta(minutes=1, seconds=grace_s):
            return self._close_if(self.cur["ts"] + timedelta(minutes=1))
        return []

    def _close_if(self, minute: datetime) -> list[dict[str, Any]]:
        if self.cur is None or minute <= self.cur["ts"]:
            return []
        done, self.cur = self.cur, None
        self.skip_until = done["ts"] + timedelta(minutes=1)   # a closed minute never reopens
        return [done]


def aggregate(rows: Sequence[Mapping[str, Any]], tf: str, coin: str) -> list[dict[str, Any]]:
    """Build tf candles from 1m rows (sorted by ts). Missing minutes are simply absent, never guessed."""
    out: dict[datetime, dict[str, Any]] = {}
    for r in rows:
        b = bucket_start(r["ts"], tf)
        c = out.get(b)
        if c is None:
            out[b] = {"coin": coin, "tf": tf, "ts": b, "o": r["o"], "h": r["h"], "l": r["l"], "c": r["c"],
                      "v": r["v"], "source": "built.1m"}
        else:
            c["h"], c["l"], c["c"], c["v"] = max(c["h"], r["h"]), min(c["l"], r["l"]), r["c"], c["v"] + r["v"]
    return [out[k] for k in sorted(out)]


def build_higher(con: sqlite3.Connection, coin: str, start: datetime, end: datetime,
                 tfs: Sequence[str]) -> int:
    """Rebuild 5m/15m/1h buckets inside [start, end) from stored 1m rows.

    Only buckets we saw from their first minute are built: a partial bucket would be a guess.
    """
    written = 0
    first = con.execute("SELECT MIN(ts) FROM candles WHERE coin=? AND tf='1m'", (coin,)).fetchone()[0]
    if first is None:
        return 0
    for tf in tfs:
        lo, hi = bucket_start(max(start, datetime.fromisoformat(first)), tf), bucket_start(end, tf)
        if lo < max(start, datetime.fromisoformat(first)):
            lo += timedelta(minutes=TF_MIN[tf])            # a bucket we didn't see from its start is skipped
        rows = [{"ts": datetime.fromisoformat(r[0]), "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
                for r in con.execute(
                    "SELECT ts,o,h,l,c,v FROM candles WHERE coin=? AND tf='1m' AND ts>=? AND ts<? "
                    "ORDER BY ts",
                    (coin, db.iso(lo), db.iso(hi)))]
        written += db.upsert_candles(con, aggregate(rows, tf, coin))
    return written


# ---------- guards ----------

@dataclass
class TickGuard:
    """A price that jumps over the limit in one tick with no volume is a bad tick: dropped and logged."""

    jump_pct: float
    last: dict[str, float] = field(default_factory=dict)

    def ok(self, coin: str, px: float, volume: float) -> bool:
        prev = self.last.get(coin)
        if prev and volume <= 0 and abs(px / prev - 1) * 100 > self.jump_pct:
            log.warning("bad tick dropped", coin=coin, px=px, prev=prev)
            return False
        self.last[coin] = px
        return True


@dataclass
class Staleness:
    """A gap over gap_s makes a coin stale until clean_min minutes pass with no gap."""

    gap_s: float
    clean_min: float
    last_tick: dict[str, datetime] = field(default_factory=dict)
    clean_since: dict[str, datetime] = field(default_factory=dict)

    def tick(self, coin: str, ts: datetime) -> None:
        last = self.last_tick.get(coin)
        if last is None or (ts - last).total_seconds() > self.gap_s:
            self.clean_since[coin] = ts
        self.last_tick[coin] = max(ts, last) if last else ts

    def is_stale(self, coin: str, now: datetime) -> bool:
        last = self.last_tick.get(coin)
        if last is None or (now - last).total_seconds() > self.gap_s:
            return True
        return now - self.clean_since[coin] < timedelta(minutes=self.clean_min)

    def age_s(self, coins: Sequence[str], now: datetime) -> dict[str, float | None]:
        return {c: round((now - t).total_seconds(), 1) if (t := self.last_tick.get(c)) else None
                for c in coins}


@dataclass
class SeenIds:
    """Remembers recent trade ids so the same trade is never counted twice."""

    size: int
    order: deque[str] = field(default_factory=deque)
    ids: set[str] = field(default_factory=set)

    def first_time(self, trade_id: str) -> bool:
        if trade_id in self.ids:
            return False
        self.ids.add(trade_id)
        self.order.append(trade_id)
        if len(self.order) > self.size:
            self.ids.discard(self.order.popleft())
        return True


# ---------- backfill ----------

def valid_ohlcv(r: Sequence[Any]) -> bool:
    """A candle with a missing value or impossible prices is bad data: dropped, never repaired."""
    if len(r) < 6 or any(not isinstance(x, int | float) or isinstance(x, bool) for x in r[:6]):
        return False
    _, o, h, low, c, v = r[:6]
    return bool(min(o, h, low, c) > 0 and h >= max(o, c) and low <= min(o, c) and v >= 0)


def ohlcv_rows(coin: str, raw: Sequence[Sequence[Any]], source: str) -> list[dict[str, Any]]:
    good = [r for r in raw if valid_ohlcv(r)]
    bad = [r for r in raw if not valid_ohlcv(r)]
    if bad:  # one line per batch, not one per candle
        log.warning("bad candles dropped", coin=coin, n=len(bad), first=list(bad[0]), source=source)
    return [{"coin": coin, "tf": "1m", "ts": from_ms(r[0]), "o": r[1], "h": r[2], "l": r[3], "c": r[4],
             "v": r[5], "source": source} for r in good]


async def backfill(ex: Any, con: sqlite3.Connection, clock: Clock, *, coins: Sequence[str], quote: str,
                   days: int, tfs: Sequence[str], batch: int = 300) -> dict[str, int]:
    """1m history per coin, resumable from the backfill table. Coins run in parallel; the exchange's
    shared rateLimit keeps the total at config data.backfill_max_rps.
    """
    counts = await asyncio.gather(*(backfill_coin(ex, con, clock, coin=c, quote=quote, days=days, tfs=tfs,
                                                  batch=batch) for c in coins))
    return dict(zip(coins, counts, strict=True))


async def backfill_coin(ex: Any, con: sqlite3.Connection, clock: Clock, *, coin: str, quote: str,
                        days: int, tfs: Sequence[str], batch: int) -> int:
    now = bucket_start(clock.now(), "1m")
    start = db.backfill_done_until(con, coin) or now - timedelta(days=days)
    first, n = start, 0
    while start < now:
        since = int(start.timestamp() * 1000)
        raw = await ex.fetch_ohlcv(symbol(coin, quote), "1m", since=since, limit=batch)
        rows = [r for r in ohlcv_rows(coin, raw, "coinbase.rest") if r["ts"] < now]
        n += db.upsert_candles(con, rows)
        lo, start = start, min(now, start + timedelta(minutes=batch))
        build_higher(con, coin, bucket_start(lo, "1h"), start, tfs)   # per batch: an interrupted run keeps them
        db.backfill_mark(con, coin, start)
    log.info("backfill done", coin=coin, rows_1m=n, since=db.iso(first))
    return n
