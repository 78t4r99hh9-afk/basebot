"""Agent 05 Order Flow (page 8): can we get in and out at a fair price?

Reads the live order book (walked, never guessed), the spread, fees, and funding/open interest when a coin has
perps. Coinbase spot has no perps here, so the funding and OI parts are neutral (middle score) and never veto.
It never places an order and never trusts a book older than data.book_max_age_s.
"""

from __future__ import annotations

import sqlite3
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import structlog

from agents.base import Agent, Ctx, Vote
from core import db
from core.clock import to_local
from core.config import Config
from core.indicators import clip01

log = structlog.get_logger(agent="05 Flow")
Level = tuple[float, float]          # price, size in coins
NEUTRAL = 1 / 2                      # funding / OI part for a coin without perps (page 8: "neutral")


@dataclass(frozen=True)
class FlowRules:
    max_spread: float
    band: float
    min_depth: float
    max_slip: float
    ratio: float
    ratio_band: float
    wall_mult: float
    vanish: timedelta
    repeats: int
    wall_age: timedelta
    spoof_memory: timedelta
    max_cost: float
    profile_days: int
    thin_pct: float
    thin_mult: float
    test_sizes: tuple[float, ...]
    max_age: timedelta
    weights: Mapping[str, float]
    tz: str

    @classmethod
    def from_config(cls, cfg: Config) -> FlowRules:
        g = cfg.get
        return cls(max_spread=g("flow.max_spread_pct"), band=g("flow.depth_band_pct"),
                   min_depth=g("flow.min_depth_usd"),
                   max_slip=g("flow.max_slippage_pct"), ratio=g("flow.bid_ask_ratio"),
                   ratio_band=g("flow.bid_ask_band_pct"), wall_mult=g("flow.spoof_wall_mult"),
                   vanish=timedelta(seconds=g("flow.spoof_vanish_s")), repeats=g("flow.spoof_repeats"),
                   wall_age=timedelta(seconds=g("flow.wall_min_age_s")),
                   spoof_memory=timedelta(minutes=g("flow.spoof_memory_min")),
                   max_cost=g("flow.max_cost_round_trip_pct"),
                   profile_days=g("flow.profile_days"), thin_pct=g("flow.thin_book_pct"),
                   thin_mult=g("flow.thin_book_mult"), test_sizes=tuple(g("flow.slip_test_sizes_usd")),
                   max_age=timedelta(seconds=g("data.book_max_age_s")), weights=g("flow.weights"),
                   tz=g("desk.timezone"))


# ---------- book math ----------

@dataclass(frozen=True)
class Book:
    bids: tuple[Level, ...]          # best first
    asks: tuple[Level, ...]          # best first
    ts: datetime                     # when we received it

    @property
    def mid(self) -> float:
        return (self.bids[0][0] + self.asks[0][0]) / 2

    @property
    def spread_pct(self) -> float:
        return (self.asks[0][0] - self.bids[0][0]) / self.mid * 100


def snapshot(book: Mapping[str, Any], ts: datetime) -> Book | None:
    """Copy a ccxt book (which ccxt keeps mutating) into a frozen one. None if a side is empty or crossed."""
    bids = tuple((float(p), float(q)) for p, q, *_ in book.get("bids", ()) if float(q) > 0)
    asks = tuple((float(p), float(q)) for p, q, *_ in book.get("asks", ()) if float(q) > 0)
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        return None
    return Book(bids, asks, ts)


def in_band(levels: Sequence[Level], mid: float, pct: float) -> list[Level]:
    lo, hi = mid * (1 - pct / 100), mid * (1 + pct / 100)
    return [(p, q) for p, q in levels if lo <= p <= hi]


def depth_usd(levels: Sequence[Level], skip: set[float] | frozenset[float] = frozenset()) -> float:
    return sum(p * q for p, q in levels if p not in skip)


def walk(levels: Sequence[Level], usd: float) -> float | None:
    """Slippage % of a market order for `usd`, filled level by level from the best price. None = book too thin."""
    left, coins, best = usd, 0.0, levels[0][0] if levels else 0.0
    for p, q in levels:
        take = min(left, p * q)
        coins += take / p
        left -= take
        if left <= 0:
            return abs(usd / coins / best - 1) * 100
    return None


def walls(levels: Sequence[Level], mult: float) -> set[float]:
    """Prices whose USD size is over `mult` x the average level size on that side."""
    if not levels:
        return set()
    avg = depth_usd(levels) / len(levels)
    return {p for p, q in levels if p * q > mult * avg}


# ---------- live state: walls, spoofs, the latest book ----------

@dataclass
class WallTracker:
    """Per coin and side: when each wall appeared, and walls that vanished fast (spoofs)."""

    rules: FlowRules
    born: dict[tuple[str, str, float], datetime] = field(default_factory=dict)
    size: dict[tuple[str, str, float], float] = field(default_factory=dict)
    vanished: dict[tuple[str, str, float], deque[datetime]] = field(default_factory=dict)

    def update(self, coin: str, side: str, levels: Sequence[Level], now_walls: set[float], now: datetime) -> None:
        """A wall "vanished" only if it was pulled: its price is still inside the visible book and on the
        passive side of the best price, but the size is gone (under half). A wall that scrolled out of the
        50-level window, was traded through, or merely stopped being 5x a moving average was not pulled."""
        usd = {p: p * q for p, q in levels}
        best, worst = (levels[0][0], levels[-1][0]) if levels else (0.0, 0.0)
        lo, hi = min(best, worst), max(best, worst)
        for p in now_walls:
            self.born.setdefault((coin, side, p), now)
            self.size.setdefault((coin, side, p), usd[p])
        for key in [k for k in self.born if k[0] == coin and k[1] == side and k[2] not in now_walls]:
            born, was = self.born.pop(key), self.size.pop(key, 0.0)
            pulled = lo <= key[2] <= hi and usd.get(key[2], 0.0) < was / 2
            if pulled and now - born <= self.rules.vanish:
                self.vanished.setdefault(key, deque()).append(now)
        for q in self.vanished.values():
            while q and now - q[0] > self.rules.spoof_memory:
                q.popleft()

    def spoofs(self, coin: str, side: str) -> set[float]:
        n = self.rules.repeats
        return {k[2] for k, q in self.vanished.items() if k[0] == coin and k[1] == side and len(q) >= n}

    def ignored(self, coin: str, side: str, now: datetime) -> set[float]:
        """Spoof prices plus walls younger than wall_min_age_s: neither counts as depth."""
        young = {k[2] for k, t in self.born.items() if k[0] == coin and k[1] == side and now - t < self.rules.wall_age}
        return self.spoofs(coin, side) | young


@dataclass
class BookWatch:
    """Fed by the feed's book hook. Keeps the latest frozen book per coin and the wall history."""

    rules: FlowRules
    books: dict[str, Book] = field(default_factory=dict)
    tracker: WallTracker | None = None

    def __post_init__(self) -> None:
        self.tracker = self.tracker or WallTracker(self.rules)

    def on_book(self, coin: str, book: Mapping[str, Any], now: datetime) -> None:
        snap = snapshot(book, now)
        if snap is None:
            return
        self.books[coin] = snap
        assert self.tracker is not None
        for side, levels in (("bid", snap.bids), ("ask", snap.asks)):
            self.tracker.update(coin, side, levels, walls(in_band(levels, snap.mid, self.rules.ratio_band),
                                                          self.rules.wall_mult), now)

    def view(self, coin: str, now: datetime) -> dict[str, Any] | None:
        """What the agent needs, computed on the loop thread: book plus the prices to ignore."""
        b = self.books.get(coin)
        if b is None or self.tracker is None:
            return None
        return {"book": b, "ignore_bid": self.tracker.ignored(coin, "bid", now),
                "ignore_ask": self.tracker.ignored(coin, "ask", now),
                "spoofs": len(self.tracker.spoofs(coin, "bid")) + len(self.tracker.spoofs(coin, "ask"))}


# ---------- night profile (page 8): normal depth per coin per local hour, last 14 days ----------

def night_profile(con: sqlite3.Connection, coin: str, now: datetime, r: FlowRules) -> tuple[float, float] | None:
    """(avg spread %, avg min(depth_bid, depth_ask) USD) for this local hour over the last N days, today excluded."""
    hour = to_local(now, r.tz).hour
    since = now - timedelta(days=r.profile_days)
    today = now - timedelta(hours=1)
    rows = con.execute("SELECT ts, spread_pct, MIN(depth_bid, depth_ask) FROM book WHERE coin=? AND ts>=? AND ts<?",
                       (coin, db.iso(since), db.iso(today))).fetchall()
    same = [(s, d) for ts, s, d in rows if to_local(datetime.fromisoformat(ts), r.tz).hour == hour]
    if not same:
        return None
    return sum(s for s, _ in same) / len(same), sum(d for _, d in same) / len(same)


# ---------- the vote ----------

@dataclass(frozen=True)
class FlowRead:
    spread_pct: float
    depth_bid: float
    depth_ask: float
    ratio: float
    slips: Mapping[float, float | None]       # size -> buy slippage %
    sell_slips: Mapping[float, float | None]
    cost: Mapping[float, float | None]        # size -> round-trip cost % (fees + slippage both ways + spread)
    spoofs: int
    max_ok: float | None                      # biggest size that passes slippage and cost


def round_trip(fee_pct: float, spread_pct: float, buy: float | None, sell: float | None, style: str) -> float | None:
    """Cost to trade, %. Taker: fee in and out, the spread, and walking the book both ways. Maker: post-only
    orders rest on the book, so fee in and out only (a stop-out still crosses: shown apart as stop_cost)."""
    if buy is None or sell is None:
        return None
    return 2 * fee_pct if style == "maker" else 2 * fee_pct + spread_pct + buy + sell


def passes(x: float | None, limit: float) -> bool:
    return x is not None and x <= limit


def read_book(view: Mapping[str, Any], sizes: Sequence[float], fee_pct: float, r: FlowRules,
              style: str = "taker") -> FlowRead:
    b: Book = view["book"]
    bids1, asks1 = in_band(b.bids, b.mid, r.band), in_band(b.asks, b.mid, r.band)
    bid2, ask2 = in_band(b.bids, b.mid, r.ratio_band), in_band(b.asks, b.mid, r.ratio_band)
    ib, ia = view["ignore_bid"], view["ignore_ask"]
    clean_bids = [lv for lv in b.bids if lv[0] not in ib]
    clean_asks = [lv for lv in b.asks if lv[0] not in ia]
    slips = {s: walk(clean_asks, s) for s in sizes}
    sell = {s: walk(clean_bids, s) for s in sizes}
    cost = {s: round_trip(fee_pct, b.spread_pct, slips[s], sell[s], style) for s in sizes}
    ok = [s for s in sizes if passes(slips[s], r.max_slip) and passes(cost[s], r.max_cost)]
    da = depth_usd(ask2, ia)
    return FlowRead(b.spread_pct, depth_usd(bids1, ib), depth_usd(asks1, ia), depth_usd(bid2, ib) / da if da else 0.0,
                    slips, sell, cost, view["spoofs"], max(ok) if ok else None)


def flow_vote(f: FlowRead, size: float, profile: tuple[float, float] | None, r: FlowRules
              ) -> tuple[float, bool, list[str]]:
    """Score, veto, reasons. Funding and OI are neutral: Coinbase spot has no perps."""
    w = r.weights
    balance = clip01((f.ratio - 1) / (r.ratio - 1) / 2 + NEUTRAL)
    spread_norm = clip01(f.spread_pct / r.max_spread)
    perps = (w["funding_edge"] + w["oi_signal"]) * NEUTRAL
    score = w["depth_balance"] * balance + w["spread"] * (1 - spread_norm) + perps
    slip, cost = f.slips[size], f.cost[size]
    slip_s = f"{slip:.2f}%" if slip is not None else "book too thin"
    reasons = [f"spread {f.spread_pct:.2f}% depth ${f.depth_bid / 1e3:.0f}k/${f.depth_ask / 1e3:.0f}k, "
               f"slip {slip_s} for ${size:,.0f}, cost {cost:.2f}% rt" if cost is not None else
               f"spread {f.spread_pct:.2f}% depth ${f.depth_bid / 1e3:.0f}k/${f.depth_ask / 1e3:.0f}k, slip {slip_s}"]
    vetoes = []
    if f.spread_pct > r.max_spread:
        vetoes.append(f"spread {f.spread_pct:.2f}% > {r.max_spread}%")
    if min(f.depth_bid, f.depth_ask) < r.min_depth:
        vetoes.append(f"thin book: depth {r.band:g}% under ${r.min_depth / 1e3:.0f}k")
    if slip is None or slip > r.max_slip:
        vetoes.append(f"slippage {slip_s} > {r.max_slip}%")
    if cost is None or cost > r.max_cost:
        vetoes.append(f"cost to trade {cost:.2f}% > {r.max_cost}% round trip" if cost is not None else "cost unknown")
    if profile and profile[1] > 0 and min(f.depth_bid, f.depth_ask) < profile[1] * (1 - r.thin_pct / 100):
        score *= r.thin_mult
        reasons.append(f"book {100 - min(f.depth_bid, f.depth_ask) / profile[1] * 100:.0f}% thinner than its usual "
                       f"for this hour: x{r.thin_mult}")
    if f.spoofs:
        reasons.append(f"{f.spoofs} spoof wall(s) ignored")
    if vetoes and f.max_ok is not None and f.max_ok < size:
        reasons.append(f"ok up to ${f.max_ok:,.0f}: resize instead of skip")
    reasons += vetoes
    return round(score, 4), bool(vetoes), reasons


@dataclass
class OrderFlow(Agent):
    """Reads ctx.data["flow"] (BookWatch.view), ["size_usd"], ["fee_pct"], ["flow_profile"]."""

    rules: FlowRules
    name: str = "05 Flow"

    def run(self, ctx: Ctx) -> Vote:
        view = ctx.data.get("flow")
        if not view:
            return Vote(self.name, ctx.coin, "none", 0.0, False, ("no order book yet",), 0.0)
        age = ctx.now - view["book"].ts
        if age > self.rules.max_age:
            return Vote(self.name, ctx.coin, "none", 0.0, False, (f"book {age.total_seconds():.0f}s old: not trusted",),
                        0.0)
        size = float(ctx.data.get("size_usd") or max(self.rules.test_sizes))
        sizes = sorted({size, *self.rules.test_sizes})
        f = read_book(view, sizes, float(ctx.data["fee_pct"]), self.rules, str(ctx.data.get("order_style", "taker")))
        score, veto, reasons = flow_vote(f, size, ctx.data.get("flow_profile"), self.rules)
        levels = {"spread_pct": round(f.spread_pct, 4), "depth_1pct_usd": [round(f.depth_bid), round(f.depth_ask)],
                  "slip_est_pct": f.slips[size], "cost_rt_pct": f.cost[size], "funding_8h": None, "oi_1h_chg": None,
                  "spoof_walls": f.spoofs, "max_ok_usd": f.max_ok, "size_usd": size,
                  "bid_ask_ratio": round(f.ratio, 3)}
        return Vote(self.name, ctx.coin, "buy" if not veto else "none", score, veto, tuple(reasons), 0.0,
                    levels=levels)


# ---------- fees ----------

@dataclass
class Fees:
    """Fees per side, %. From the account (needs API keys) or ccxt's table for the base tier, refreshed daily.

    `style` is the owner's order style (execution.order_style): "maker" = post-only limit orders resting on the
    book (owner's choice C, 2026-12-03), "taker" = orders that cross the spread."""

    style: str = "maker"
    taker: float = 0.0
    maker: float = 0.0
    source: str = "unknown"
    at: datetime | None = None

    @property
    def pct(self) -> float:
        """The fee one side of a planned trade pays in this style."""
        return self.maker if self.style == "maker" else self.taker

    async def refresh(self, ex: Any, symbol: str, now: datetime, have_keys: bool) -> None:
        if have_keys:
            row = (await ex.fetch_trading_fees())[symbol]
            self.source = "your account (API)"
        else:
            row = (await ex.load_markets())[symbol]
            self.source = "ccxt table, base tier (no API keys yet)"
        self.taker, self.maker, self.at = float(row["taker"]) * 100, float(row["maker"]) * 100, now
        log.info("fees", style=self.style, maker_pct=self.maker, taker_pct=self.taker, source=self.source)
