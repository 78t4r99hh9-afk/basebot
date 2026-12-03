"""Live feed (page 3): websocket trades and top-N book per coin, REST fallback, health rows.

Websocket down: fall back to REST every N seconds and publish ONE ws_down event per outage, not 100.
"""

from __future__ import annotations

import asyncio
import resource
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import structlog

from core import data, db
from core.bus import Bus, Event, Kind
from core.clock import Clock, cpu_s, from_ms, perf_ms
from core.config import Config

log = structlog.get_logger(agent="data")
WS, REST = "coinbase.ws", "coinbase.rest"


@dataclass(frozen=True)
class FeedSettings:
    """The config numbers the feed uses, read once from config.yaml."""

    quote: str
    book_levels: int
    book_row_every_s: float
    depth_band_pct: float
    rest_every_s: float
    health_every_s: float
    grace_s: float
    confirm_delay_s: float
    seen_ids: int
    higher_tfs: tuple[str, ...]

    @classmethod
    def from_config(cls, cfg: Config) -> FeedSettings:
        g = cfg.get
        return cls(quote=g("desk.quote"), book_levels=g("data.book_levels"),
                   book_row_every_s=g("data.book_row_every_s"), depth_band_pct=g("flow.depth_band_pct"),
                   rest_every_s=g("data.ws_fallback_rest_s"), health_every_s=g("data.health_every_s"),
                   grace_s=g("data.candle_close_grace_s"),
                   confirm_delay_s=g("data.rest_confirm_delay_s"), seen_ids=g("data.seen_trade_ids"),
                   higher_tfs=tuple(g("data.candle_tfs_built")))


def book_row(coin: str, book: Mapping[str, Any], ts: datetime, band_pct: float,
             source: str) -> dict[str, Any] | None:
    """Best bid/ask, spread and USD depth within band_pct of mid on each side."""
    bids, asks = book.get("bids") or [], book.get("asks") or []
    if not bids or not asks:
        return None
    bid, ask = float(bids[0][0]), float(asks[0][0])
    mid = (bid + ask) / 2
    lo, hi = mid * (1 - band_pct / 100), mid * (1 + band_pct / 100)
    depth_bid = sum(float(p) * float(q) for p, q, *_ in bids if float(p) >= lo)
    depth_ask = sum(float(p) * float(q) for p, q, *_ in asks if float(p) <= hi)
    return {"coin": coin, "ts": ts, "bid": bid, "ask": ask, "depth_bid": round(depth_bid, 2),
            "depth_ask": round(depth_ask, 2), "spread_pct": (ask - bid) / mid * 100, "source": source}


@dataclass
class Feed:
    """Turns exchange streams into clean rows and bus events for a fixed list of coins."""

    ex: Any
    con: sqlite3.Connection
    bus: Bus
    clock: Clock
    s: FeedSettings
    coins: list[str]
    guard: data.TickGuard
    stale: data.Staleness
    ws_up: bool = True
    lag_ms: float = 0.0
    builders: dict[str, data.CandleBuilder] = field(default_factory=dict)
    seen: dict[str, data.SeenIds] = field(default_factory=dict)
    last_book: dict[str, datetime] = field(default_factory=dict)
    was_stale: dict[str, bool] = field(default_factory=dict)
    confirmed_until: datetime | None = None
    tasks: dict[str, list[asyncio.Task[None]]] = field(default_factory=dict)
    trade_hooks: list[Callable[[str, Mapping[str, Any]], None]] = field(default_factory=list)
    book_hooks: list[Callable[[str, Mapping[str, Any], datetime], None]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.coins = list(self.coins)
        for c in self.coins:
            self.builders[c] = data.CandleBuilder(c, WS)
            self.seen[c] = data.SeenIds(self.s.seen_ids)

    def set_coins(self, coins: Sequence[str]) -> tuple[list[str], list[str]]:
        """Follow the shortlist: subscribe new coins, drop the ones that left. Returns (added, removed)."""
        added = [c for c in coins if c not in self.coins]
        removed = [c for c in self.coins if c not in coins]
        for c in removed:
            for t in self.tasks.pop(c, []):
                t.cancel()
            self.builders.pop(c, None)
            self.seen.pop(c, None)
        for c in added:
            self.builders[c] = data.CandleBuilder(c, WS)
            self.seen[c] = data.SeenIds(self.s.seen_ids)
        self.coins = list(coins)
        for c in added:
            self.start_coin(c)
        return added, removed

    def start_coin(self, coin: str) -> None:
        self.tasks[coin] = [asyncio.create_task(self.trades_loop(coin)), asyncio.create_task(self.book_loop(coin))]

    def emit(self, kind: Kind, coin: str, source: str, **info: Any) -> None:
        self.bus.publish(Event(kind, coin, self.clock.now(), source, info))

    # ----- inputs -----

    def on_trade(self, coin: str, t: Mapping[str, Any]) -> None:
        if coin not in self.seen or not self.seen[coin].first_time(str(t["id"])):
            return
        ts, px, qty = from_ms(t["timestamp"]), float(t["price"]), float(t["amount"])
        if not self.guard.ok(coin, px, qty):
            self.emit("bad_tick", coin, WS, px=px)
            return
        self.stale.tick(coin, ts)
        for hook in self.trade_hooks:
            try:
                hook(coin, t)
            except Exception as err:  # noqa: BLE001 - a broken listener never stops the feed
                log.error("trade hook crashed", coin=coin, error=f"{type(err).__name__}: {err}")
        for candle in self.builders[coin].add(ts, px, qty):
            self.store_candle(candle)

    def on_book(self, coin: str, book: Mapping[str, Any], source: str) -> None:
        now = self.clock.now()
        for hook in self.book_hooks:              # every update: the spoof filter needs to see walls come and go
            try:
                hook(coin, book, now)
            except Exception as err:  # noqa: BLE001 - a broken listener never stops the feed
                log.error("book hook crashed", coin=coin, error=f"{type(err).__name__}: {err}")
        last = self.last_book.get(coin)
        if last and (now - last).total_seconds() < self.s.book_row_every_s:
            return
        row = book_row(coin, book, now, self.s.depth_band_pct, source)
        if row is None:
            return
        if not self.guard.ok(coin, (row["bid"] + row["ask"]) / 2, 0.0):
            self.emit("bad_tick", coin, source, px=(row["bid"] + row["ask"]) / 2)
            return
        self.last_book[coin] = now
        self.stale.tick(coin, now)
        db.insert_book(self.con, row)
        self.emit("book", coin, source, spread_pct=row["spread_pct"])

    def store_candle(self, candle: dict[str, Any]) -> None:
        db.upsert_candles(self.con, [candle])
        end = candle["ts"] + timedelta(minutes=1)
        for tf in self.s.higher_tfs:
            if data.bucket_start(end, tf) == end:
                data.build_higher(self.con, candle["coin"], end - timedelta(minutes=data.TF_MIN[tf]), end,
                                  [tf])
        self.emit("candle", candle["coin"], candle["source"], tf="1m", ts=db.iso(candle["ts"]))

    # ----- connection state -----

    def down(self, coin: str, err: Exception) -> None:
        if self.ws_up:
            self.ws_up = False
            log.warning("websocket down, REST fallback", coin=coin, error=f"{type(err).__name__}: {err}")
            self.emit("ws_down", coin, WS, error=type(err).__name__)

    def up(self) -> None:
        if not self.ws_up:
            self.ws_up = True
            log.info("websocket back")
            self.emit("ws_up", "*", WS)

    def check_stale(self) -> None:
        now = self.clock.now()
        for c in list(self.coins):
            for candle in self.builders[c].flush(now, self.s.grace_s):
                self.store_candle(candle)
            is_stale = self.stale.is_stale(c, now)
            if self.was_stale.get(c) is not None and is_stale != self.was_stale[c]:
                self.emit("stale" if is_stale else "fresh", c, "data")
            self.was_stale[c] = is_stale

    # ----- loops -----

    async def trades_loop(self, coin: str) -> None:
        sym = data.symbol(coin, self.s.quote)
        while True:
            try:
                trades = await self.ex.watch_trades(sym)
                self.up()
                for t in sorted(trades, key=lambda t: (t["timestamp"], str(t["id"]))):
                    self.on_trade(coin, t)
            except Exception as err:  # noqa: BLE001 - any ws failure = fall back, keep going
                self.down(coin, err)
                await self.clock.sleep(self.s.rest_every_s)

    async def book_loop(self, coin: str) -> None:
        sym = data.symbol(coin, self.s.quote)
        while True:
            try:
                book = await self.ex.watch_order_book(sym, self.s.book_levels)
                self.up()
                self.on_book(coin, book, WS)
            except Exception as err:  # noqa: BLE001
                self.down(coin, err)
                await self.clock.sleep(self.s.rest_every_s)

    async def rest_loop(self) -> None:
        """Every few seconds: full REST poll while the websocket is down; otherwise, once per closed
        minute, replace the trade-built 1m candles with the exchange's own (the same candles replay uses).
        """
        while True:
            minute = data.bucket_start(self.clock.now() - timedelta(seconds=self.s.confirm_delay_s), "1m")
            if not self.ws_up:
                await self.rest_poll(book=True)
            elif self.confirmed_until is None or minute > self.confirmed_until:
                await self.rest_poll(book=False)
                self.confirmed_until = minute
            await self.clock.sleep(min(self.s.rest_every_s, self.s.confirm_delay_s))

    async def rest_poll(self, book: bool = True) -> None:
        cutoff = data.bucket_start(self.clock.now(), "1m")
        for coin in list(self.coins):
            sym = data.symbol(coin, self.s.quote)
            try:
                raw = await self.ex.fetch_ohlcv(sym, "1m", limit=3)
                for c in data.ohlcv_rows(coin, raw, REST):
                    if c["ts"] < cutoff:
                        if not self.ws_up:
                            self.stale.tick(coin, c["ts"] + timedelta(minutes=1))
                        self.store_candle(c)
                if book:
                    self.on_book(coin, await self.ex.fetch_order_book(sym, self.s.book_levels), REST)
            except Exception as err:  # noqa: BLE001
                log.warning("REST poll failed", coin=coin, error=f"{type(err).__name__}: {err}")

    async def minute_loop(self) -> None:
        while True:
            self.check_stale()
            await self.clock.sleep(1)

    async def lag_loop(self) -> None:
        while True:
            t0 = perf_ms()
            await self.clock.sleep(1)
            self.lag_ms = max(0.0, perf_ms() - t0 - 1000)

    async def health_loop(self) -> None:
        cpu0, t0 = cpu_s(), perf_ms()
        while True:
            await self.clock.sleep(self.s.health_every_s)
            cpu1, t1 = cpu_s(), perf_ms()
            db.insert_health(self.con, self.health_row((cpu1 - cpu0) * 1000 / max(t1 - t0, 1) * 100))
            cpu0, t0 = cpu1, t1

    def health_row(self, cpu_pct: float) -> dict[str, Any]:
        now = self.clock.now()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ram_mb = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
        return {"ts": now, "ws_connected": self.ws_up, "tick_age_s": self.stale.age_s(self.coins, now),
                "db_bytes": db.size_bytes(self.con), "loop_lag_ms": round(self.lag_ms, 1),
                "cpu_pct": round(cpu_pct, 1), "ram_mb": round(ram_mb, 1)}

    async def run(self, seconds: float | None) -> None:
        """Run every loop for `seconds` of clock time (None = forever), then stop them all."""
        for c in self.coins:
            self.start_coin(c)
        tasks = [asyncio.create_task(f()) for f in
                  (self.rest_loop, self.minute_loop, self.lag_loop, self.health_loop)]
        end = None if seconds is None else self.clock.now() + timedelta(seconds=seconds)
        try:
            while end is None or self.clock.now() < end:
                await self.clock.sleep(1)
        finally:
            tasks += [t for ts in self.tasks.values() for t in ts]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
