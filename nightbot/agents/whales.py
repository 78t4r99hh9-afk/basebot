"""Agent 03 Whale Watch (page 6): who is buying, who is dumping, and how fast.

WhaleTape reads every trade from the websocket in real time and turns big ones into events:
  tape    one trade over max(whales.trade_usd, whales.trade_pct_1h_volume of the coin's 1h volume)
  cluster 4+ same-side trades within 30 s adding up over $60k (whale-sized trades are not reused)
  chain   transfers into/out of known exchange wallets (no chain feed configured yet: none arrive)
WhaleWatch scores those events for the Chief. It never buys because of one whale alone, never counts the
same trade twice, and a chain-only signal never triggers an entry by itself.
"""

from __future__ import annotations

import math
import sqlite3
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal

import structlog

from agents.base import Agent, Ctx, Vote
from core import data, db
from core.bus import Bus, Event
from core.clock import Clock, from_ms
from core.config import Config
from core.indicators import clip01, pct

log = structlog.get_logger(agent="03 Whale")
Kind = Literal["tape", "cluster", "chain"]


@dataclass(frozen=True)
class WhaleEvent:
    coin: str
    ts: datetime
    side: str            # buy / sell (taker side; for chain: "buy" = outflow from an exchange)
    usd: float
    kind: Kind
    px: float
    trade_id: str
    wallet: str | None = None


@dataclass(frozen=True)
class WhaleRules:
    trade_usd: float
    trade_pct: float
    cluster_n: int
    cluster_window: timedelta
    cluster_usd: float
    buy_n: int
    buy_window: timedelta
    ratio: float
    max_move: float
    dump_n: int
    dump_usd: float
    dump_window: timedelta
    dump_chain_usd: float
    repeat_mult: float
    max_age: timedelta
    map_window: timedelta
    bubble: tuple[float, float]
    weights: Mapping[str, float]
    cluster_full: float
    chain_full: float
    yes_bar: float
    seen_ids: int

    @classmethod
    def from_config(cls, cfg: Config) -> WhaleRules:
        g = cfg.get

        def mins(key: str) -> timedelta:
            return timedelta(minutes=g(key))

        lo, hi = g("whales.map_bubble_px")
        return cls(trade_usd=g("whales.trade_usd"), trade_pct=g("whales.trade_pct_1h_volume"),
                   cluster_n=g("whales.cluster_trades"), cluster_window=timedelta(seconds=g("whales.cluster_window_s")),
                   cluster_usd=g("whales.cluster_usd"), buy_n=g("whales.buy_count"),
                   buy_window=mins("whales.buy_window_min"),
                   ratio=g("whales.buy_sell_ratio"), max_move=g("whales.max_move_pct"), dump_n=g("whales.dump_sells"),
                   dump_usd=g("whales.dump_sell_usd"), dump_window=mins("whales.dump_window_min"),
                   dump_chain_usd=g("whales.dump_chain_inflow_usd"), repeat_mult=g("whales.repeat_wallet_mult"),
                   max_age=mins("whales.max_age_min"), map_window=mins("whales.map_window_min"), bubble=(lo, hi),
                   weights=g("whales.weights"), cluster_full=g("whales.cluster_full_usd"),
                   chain_full=g("whales.chain_full_usd"), yes_bar=g("chief.agent_over_score"),
                   seen_ids=g("data.seen_trade_ids"))


# ---------- tape: trades -> events ----------

@dataclass
class WhaleTape:
    """Stateful detector, fed every trade. Emits events to `sinks`; fires `on_dump` once per dump."""

    rules: WhaleRules
    vol_usd_1h: Callable[[str], float]
    sinks: list[Callable[[WhaleEvent], None]] = field(default_factory=list)
    on_dump: Callable[[str, str, datetime], None] | None = None
    events: dict[str, deque[WhaleEvent]] = field(default_factory=dict)
    pending: dict[tuple[str, str], deque[tuple[datetime, float, str, float]]] = field(default_factory=dict)
    seen: dict[str, data.SeenIds] = field(default_factory=dict)
    last_px: dict[str, float] = field(default_factory=dict)
    dumping: dict[str, bool] = field(default_factory=dict)

    def threshold(self, coin: str) -> float:
        return max(self.rules.trade_usd, self.rules.trade_pct / 100 * self.vol_usd_1h(coin))

    def on_trade(self, coin: str, t: Mapping[str, Any]) -> None:
        self.read(coin, t)

    def read(self, coin: str, t: Mapping[str, Any]) -> list[WhaleEvent]:
        """One trade in, any whale events it made out."""
        tid = str(t["id"])
        if not self.seen.setdefault(coin, data.SeenIds(self.rules.seen_ids)).first_time(tid):
            return []
        ts, px, qty, side = from_ms(t["timestamp"]), float(t["price"]), float(t["amount"]), str(t["side"])
        usd = px * qty
        self.last_px[coin] = px
        if usd > self.threshold(coin):
            out = [WhaleEvent(coin, ts, side, usd, "tape", px, tid)]
        else:
            out = self.cluster(coin, side, (ts, usd, tid, px))
        for ev in out:
            self.add(ev)
        return out

    def cluster(self, coin: str, side: str, item: tuple[datetime, float, str, float]) -> list[WhaleEvent]:
        """item = (ts, usd, trade_id, px) of one trade under the whale size."""
        ts = item[0]
        q = self.pending.setdefault((coin, side), deque())
        q.append(item)
        while q and ts - q[0][0] > self.rules.cluster_window:
            q.popleft()
        total = sum(x[1] for x in q)
        if len(q) < self.rules.cluster_n or total <= self.rules.cluster_usd:
            return []
        first = q[0]
        q.clear()                                    # used trades never form a second cluster
        return [WhaleEvent(coin, ts, side, total, "cluster", first[3], f"cl-{first[2]}")]

    def add(self, ev: WhaleEvent) -> None:
        q = self.events.setdefault(ev.coin, deque())
        q.append(ev)
        while q and ev.ts - q[0].ts > self.rules.map_window:
            q.popleft()
        for sink in self.sinks:
            sink(ev)
        self.check_dump(ev.coin, ev.ts)

    def check_dump(self, coin: str, now: datetime) -> None:
        reason = dump_reason(self.recent(coin, now, self.rules.dump_window), self.rules)
        was = self.dumping.get(coin, False)
        self.dumping[coin] = reason is not None
        if reason and not was:
            log.warning("dump signal", coin=coin, reason=reason)
            if self.on_dump:
                self.on_dump(coin, reason, now)

    def recent(self, coin: str, now: datetime, window: timedelta) -> list[WhaleEvent]:
        return [e for e in self.events.get(coin, ()) if now - e.ts <= window]


def dump_reason(events: Sequence[WhaleEvent], r: WhaleRules) -> str | None:
    """2+ whale sells over $80k in 5 min, or an on-chain inflow over $500k. Events already windowed."""
    big = [e for e in events if e.side == "sell" and e.kind != "chain" and e.usd > r.dump_usd]
    if len(big) >= r.dump_n:
        return f"DUMP {len(big)} sells ${sum(e.usd for e in big) / 1e3:.0f}k"
    inflow = sum(e.usd for e in events if e.kind == "chain" and e.side == "sell")
    if inflow > r.dump_chain_usd:
        return f"DUMP chain inflow ${inflow / 1e3:.0f}k"
    return None


# ---------- agent: events -> vote ----------

@dataclass
class WalletMemory:
    """Wallets that sent big inflows before past drops. Public addresses only; no guessing who owns one."""

    wallets: set[str] = field(default_factory=set)

    def remember(self, wallet: str) -> None:
        self.wallets.add(wallet)

    def repeat(self, events: Sequence[WhaleEvent]) -> bool:
        return any(e.wallet in self.wallets for e in events if e.kind == "chain" and e.wallet)


def whale_score(events: Sequence[WhaleEvent], now: datetime, price: float | None, r: WhaleRules,
                memory: WalletMemory) -> tuple[float, bool, str]:
    """(score 0..1, veto, one reason line). events: this coin's recent events."""
    fresh = [e for e in events if now - e.ts <= r.max_age]                     # older data never counts
    dump = dump_reason([e for e in fresh if now - e.ts <= r.dump_window], r)
    if dump:
        return 0.0, True, f"{dump} -> VETO, exit flag sent"
    win = [e for e in fresh if now - e.ts <= r.buy_window and e.kind != "chain"]
    buys, sells = [e for e in win if e.side == "buy"], [e for e in win if e.side == "sell"]
    buy_usd, sell_usd = sum(e.usd for e in buys), sum(e.usd for e in sells)
    ratio_norm = buy_usd / (buy_usd + sell_usd) if buy_usd + sell_usd else 0.0
    cluster = clip01(sum(e.usd for e in buys if e.kind == "cluster") / r.cluster_full)
    chain = clip01(sum(e.usd for e in fresh if e.kind == "chain" and e.side == "buy") / r.chain_full)
    w = r.weights
    raw = w["buy_ratio"] * ratio_norm + w["cluster_strength"] * cluster + w["onchain_outflow"] * chain
    if memory.repeat(fresh):
        raw = clip01(raw * r.repeat_mult)
    span = math.ceil((now - buys[0].ts).total_seconds() / 60) if buys else 0
    line = f"{len(buys)} buys ${buy_usd / 1e3:.0f}k in {span} min, sells ${sell_usd / 1e3:.0f}k"
    move = pct(price, buys[0].px) if buys and price else 0.0
    if len(buys) < r.buy_n:
        return min(raw, r.yes_bar), False, f"{line} (no signal: under {r.buy_n} buys)"
    if buy_usd <= r.ratio * sell_usd:
        return min(raw, r.yes_bar), False, f"{line} (no signal: buys not {r.ratio:g}x sells)"
    if abs(move) >= r.max_move:
        return min(raw, r.yes_bar), False, f"{line} (no signal: price already moved {move:+.1f}%)"
    return round(raw, 4), False, line


@dataclass
class WhaleWatch(Agent):
    """Reads ctx.data["whales"] (this coin's recent WhaleEvents) and ctx.data["price"]."""

    rules: WhaleRules
    memory: WalletMemory = field(default_factory=WalletMemory)
    name: str = "03 Whale"

    def run(self, ctx: Ctx) -> Vote:
        events = ctx.data.get("whales", ())
        score, veto, line = whale_score(events, ctx.now, ctx.data.get("price"), self.rules, self.memory)
        return Vote(self.name, ctx.coin, "sell" if veto else "buy", score, veto, (line,), 0.0,
                    levels=whale_facts(events, ctx.now, self.rules))


def whale_facts(events: Sequence[WhaleEvent], now: datetime, r: WhaleRules) -> dict[str, Any]:
    """The numbers behind the vote, for the debate and the dashboard (same window as the score)."""
    win = [e for e in events if now - e.ts <= r.max_age and now - e.ts <= r.buy_window and e.kind != "chain"]
    buys = [e.usd for e in win if e.side == "buy"]
    return {"buy_n": len(buys), "buy_usd": round(sum(buys)), "sell_usd": round(sum(e.usd for e in win
            if e.side == "sell")), "top_buy_usd": round(max(buys, default=0.0))}


# ---------- map for the dashboard ----------

def whale_map(events: Sequence[WhaleEvent], now: datetime, r: WhaleRules) -> list[dict[str, Any]]:
    """Last 30 min: one bubble per event. Bubble area grows with USD, sized 8..40 px within the window."""
    rows = [e for e in events if now - e.ts <= r.map_window]
    top = max((e.usd for e in rows), default=0.0)
    lo, hi = r.bubble
    return [{"coin": e.coin, "side": e.side, "usd": round(e.usd), "kind": e.kind, "ts": e.ts.isoformat(),
             "size_px": round(lo + (hi - lo) * math.sqrt(e.usd / top)) if top else lo}
            for e in sorted(rows, key=lambda e: e.ts)]


# ---------- wiring: db volume, db rows, bus ----------

@dataclass
class HourVolume:
    """The coin's USD volume over the last hour of closed 1m candles, read once per minute per coin."""

    con: sqlite3.Connection
    clock: Clock
    window: timedelta
    cache: dict[str, tuple[datetime, float]] = field(default_factory=dict)

    def __call__(self, coin: str) -> float:
        minute = data.bucket_start(self.clock.now(), "1m")
        hit = self.cache.get(coin)
        if hit and hit[0] == minute:
            return hit[1]
        row = self.con.execute("SELECT COALESCE(SUM(v*c), 0) FROM candles WHERE coin=? AND tf='1m' AND ts>=? AND ts<?",
                               (coin, db.iso(minute - self.window), db.iso(minute))).fetchone()
        self.cache[coin] = (minute, float(row[0]))
        return self.cache[coin][1]


def db_sink(con: sqlite3.Connection, source: str) -> Callable[[WhaleEvent], None]:
    def sink(ev: WhaleEvent) -> None:
        if db.insert_whale(con, {"coin": ev.coin, "ts": ev.ts, "side": ev.side, "usd": round(ev.usd, 2),
                                 "wallet": ev.wallet, "source": source, "trade_id": ev.trade_id, "kind": ev.kind,
                                 "px": ev.px}):
            log.info(f"03 Whale    {ev.coin} {ev.kind} {ev.side} ${ev.usd / 1e3:.0f}k @ {ev.px:g}")
    return sink


def make_tape(cfg: Config, con: sqlite3.Connection, bus: Bus, clock: Clock, source: str = "ws") -> WhaleTape:
    """Tape -> db rows + log lines; a dump goes on the bus as a whale event the loop routes to exits."""
    rules = WhaleRules.from_config(cfg)

    def on_dump(coin: str, reason: str, now: datetime) -> None:
        bus.publish(Event("whale", coin, now, source, {"dump": True, "reason": reason}))

    return WhaleTape(rules, HourVolume(con, clock, timedelta(minutes=cfg.get("whales.volume_window_min"))),
                     [db_sink(con, source)], on_dump)


def load_events(con: sqlite3.Connection, coin: str | None, since: datetime) -> list[WhaleEvent]:
    """Whale rows back from the db (dashboard, replay)."""
    q = "SELECT coin, ts, side, usd, kind, px, trade_id, wallet FROM whales WHERE ts>=?"
    args: list[Any] = [db.iso(since)]
    if coin:
        q, args = q + " AND coin=?", [*args, coin]
    return [WhaleEvent(c, datetime.fromisoformat(ts), side, usd, kind or "tape", px or 0.0, tid, w)
            for c, ts, side, usd, kind, px, tid, w in con.execute(q + " ORDER BY ts", args)]
