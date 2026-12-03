"""Agent 01 Scanner (page 5): the shortlist. Fast and dumb: it only measures.

Drops thin, wide, new, stable, leveraged and flagged coins, scores the rest and keeps the top N,
refreshed every minute. A coin may enter the shortlist only K times per hour (no flicker).
It never adds a coin because it is trending on social, and never scores on price going up alone.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

import structlog

from core import data
from core.config import Config
from core.indicators import clip01, pct

log = structlog.get_logger(agent="01 Scanner")


@dataclass(frozen=True)
class Product:
    coin: str
    price: float
    bid: float
    ask: float
    vol24_usd: float
    high24: float
    low24: float
    listed: datetime | None
    flags: tuple[str, ...]

    @property
    def spread_pct(self) -> float:
        mid = (self.bid + self.ask) / 2
        return (self.ask - self.bid) / mid * 100 if mid > 0 and self.ask >= self.bid > 0 else float("inf")


def num(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def product_of(symbol: str, t: Mapping[str, Any], symbol_map: Mapping[str, str]) -> Product:
    """One Coinbase ticker -> Product. Status flags other than a clean "online" are kept as text."""
    info = t.get("info", {})
    flags = [f"status {info.get('status')}"] if info.get("status") not in (None, "online") else []
    flags += [k for k in ("trading_disabled", "cancel_only", "limit_only", "post_only", "view_only",
                          "is_disabled", "auction_mode") if info.get(k) is True]
    new_at = info.get("new_at")
    base = symbol.split("/", maxsplit=1)[0].upper()
    return Product(coin=symbol_map.get(base, base), price=num(info.get("price") or t.get("last")),
                   bid=num(info.get("best_bid_price")), ask=num(info.get("best_ask_price")),
                   vol24_usd=num(t.get("quoteVolume")), high24=num(info.get("high_24h")),
                   low24=num(info.get("low_24h")),
                   listed=datetime.fromisoformat(new_at.replace("Z", "+00:00")) if new_at else None,
                   flags=tuple(flags))


@dataclass(frozen=True)
class ScanRules:
    min_vol: float
    max_spread: float
    min_listed: timedelta
    drop_status: tuple[str, ...]
    stablecoins: frozenset[str]
    leveraged: tuple[str, ...]
    leveraged_min: int
    size: int
    max_entries_h: int
    weights: Mapping[str, float]
    surge_full: float
    rs_full: float
    history_days: int
    rs_hours: int

    @classmethod
    def from_config(cls, cfg: Config) -> ScanRules:
        g = cfg.get
        return cls(min_vol=g("scanner.min_volume_24h_usd"), max_spread=g("scanner.max_spread_pct"),
                   min_listed=timedelta(days=g("scanner.min_listed_days")),
                   drop_status=tuple(g("scanner.drop_status")), stablecoins=frozenset(g("scanner.stablecoins")),
                   leveraged=tuple(g("scanner.leveraged_suffixes")),
                   leveraged_min=g("scanner.leveraged_min_base_len"), size=g("scanner.shortlist_size"),
                   max_entries_h=g("scanner.max_entries_per_hour"), weights=g("scanner.weights"),
                   surge_full=g("scanner.surge_full_at"), rs_full=g("scanner.rel_strength_full_pct"),
                   history_days=g("scanner.history_days"), rs_hours=g("scanner.rel_strength_h"))


def drop_reason(p: Product, r: ScanRules, now: datetime, listed_coins: frozenset[str]) -> str | None:
    if p.coin in r.stablecoins:
        return "stablecoin"
    for suf in r.leveraged:
        rest = p.coin[: -len(suf)]
        if p.coin.endswith(suf) and len(rest) >= r.leveraged_min and rest in listed_coins:
            return "leveraged token"
    if p.flags:  # Coinbase has no "monitoring" tag: any status other than a clean "online" drops the coin
        return f"exchange flag: {', '.join(p.flags)}"
    if p.listed is None or now - p.listed < r.min_listed:
        return f"listed under {r.min_listed.days} days"
    if p.vol24_usd < r.min_vol:
        return f"24h volume ${p.vol24_usd / 1e6:.1f}M"
    if (p.bid or p.ask) and p.spread_pct > r.max_spread:   # bulk tickers carry no bid/ask: checked on the book
        return f"spread {p.spread_pct:.2f}%"
    return None


def filter_universe(products: Sequence[Product], r: ScanRules, now: datetime
                    ) -> tuple[list[Product], dict[str, str]]:
    listed = frozenset(p.coin for p in products)
    kept, dropped = [], {}
    for p in products:
        why = drop_reason(p, r, now, listed)
        if why:
            dropped[p.coin] = why
        else:
            kept.append(p)
    return kept, dropped


@dataclass(frozen=True)
class Scored:
    coin: str
    score: float
    parts: Mapping[str, float]
    why: str


def score(p: Product, *, vol_ratio: float, ret_4h: float, btc_ret_4h: float, trade_ratio: float | None,
          r: ScanRules) -> Scored:
    """score = weighted sum of vol_surge, range_break, rel_strength, trade_count; each part 0..1 (p5)."""
    surge = clip01((vol_ratio - 1) / (r.surge_full - 1))
    rng = clip01((p.price - p.low24) / (p.high24 - p.low24)) if p.high24 > p.low24 else 0.0
    rs = clip01((1 + (ret_4h - btc_ret_4h) / r.rs_full) / 2)    # equal to BTC = middle
    tc = clip01((trade_ratio - 1) / (r.surge_full - 1)) if trade_ratio is not None else 0.0
    parts = {"vol_surge": surge, "range_break": rng, "rel_strength": rs, "trade_count": tc}
    total = sum(r.weights[k] * v for k, v in parts.items())
    why = [f"vol x{vol_ratio:.1f}"]
    if p.high24 and p.price >= p.high24:
        why.append("new 24h high")
    why.append(f"{ret_4h - btc_ret_4h:+.1f}% vs BTC {r.rs_hours}h")
    return Scored(p.coin, round(total, 4), parts, ", ".join(why))


def features(c1h: Sequence[Sequence[float]], c1m: Sequence[Sequence[float]], price: float, rs_hours: int
             ) -> tuple[float, float] | None:
    """(1h volume / avg hourly volume over the history, return over rs_hours). Rows: (ts_ms,o,h,l,c,v).

    c1h: closed 1h candles for the history window; c1m: the last 60 closed 1m candles.
    """
    if len(c1h) < rs_hours + 1 or not c1m:
        return None
    avg_h = sum(x[5] for x in c1h) / len(c1h)
    vol_1h = sum(x[5] for x in c1m)
    return (vol_1h / avg_h if avg_h > 0 else 0.0), pct(price, c1h[-rs_hours][4])


@dataclass(frozen=True)
class Row:
    coin: str
    score: float
    why: str
    age_min: int


@dataclass
class Shortlist:
    """Top N by score, with the "max K entries per hour" rule against flicker."""

    size: int
    max_entries_h: int
    coins: list[str] = field(default_factory=list)
    entered: dict[str, deque[datetime]] = field(default_factory=dict)
    since: dict[str, datetime] = field(default_factory=dict)

    def update(self, ranked: Sequence[Scored], now: datetime) -> list[Row]:
        current, rows = set(self.coins), list[Row]()
        for s in ranked:
            if len(rows) >= self.size:
                break
            if s.coin not in current:
                q = self.entered.setdefault(s.coin, deque())
                while q and now - q[0] >= timedelta(hours=1):
                    q.popleft()
                if len(q) >= self.max_entries_h:
                    continue
                q.append(now)
                self.since[s.coin] = now
            rows.append(Row(s.coin, s.score, s.why, int((now - self.since[s.coin]).total_seconds() // 60)))
        self.coins = [r.coin for r in rows]
        return rows


@dataclass
class Scanner:
    """Fetches what it needs from the exchange once a minute; the loop reads .coins() without waiting."""

    ex: Any
    rules: ScanRules
    quote: str
    symbol_map: Mapping[str, str]
    shortlist: Shortlist
    rows: list[Row] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)
    hourly: dict[str, tuple[datetime, list[Any]]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, ex: Any, cfg: Config) -> Scanner:
        r = ScanRules.from_config(cfg)
        return cls(ex, r, cfg.get("desk.quote"), cfg.get("data.symbol_map"), Shortlist(r.size, r.max_entries_h))

    def coins(self) -> list[str]:
        return [r.coin for r in self.rows]

    async def refresh(self, now: datetime) -> list[Row]:
        tickers = await self.ex.fetch_tickers()
        products = [product_of(s, t, self.symbol_map) for s, t in tickers.items() if s.endswith(f"/{self.quote}")]
        kept, self.dropped = filter_universe(products, self.rules, now)
        kept = await self.check_spreads(kept, now)
        btc_price = next((p.price for p in products if p.coin == "BTC"), 0.0)
        btc, *ms = await asyncio.gather(self.measure("BTC", btc_price, now), *(self.measure(p.coin, p.price, now)
                                                                              for p in kept))
        scored = [score(p, vol_ratio=m[0], ret_4h=m[1], btc_ret_4h=btc[1], trade_ratio=None, r=self.rules)
                  for p, m in zip(kept, ms, strict=True) if m is not None and btc is not None]
        scored.sort(key=lambda s: (-s.score, s.coin))
        self.rows = self.shortlist.update(scored, now)
        top = self.rows[0] if self.rows else None
        head = f" | top {top.coin} {top.score:.2f} ({top.why})" if top else ""
        log.info(f"01 Scanner  {len(self.rows)} coins{head}", universe=len(products), passed=len(kept))
        return self.rows

    async def check_spreads(self, kept: list[Product], now: datetime) -> list[Product]:
        """Real top of book for the survivors; spread over the limit drops the coin."""
        books = await asyncio.gather(*(self.ex.fetch_order_book(data.symbol(p.coin, self.quote), 1) for p in kept),
                                     return_exceptions=True)
        out = []
        for p, b in zip(kept, books, strict=True):
            if isinstance(b, BaseException) or not b.get("bids") or not b.get("asks"):
                self.dropped[p.coin] = "no order book"
                continue
            q = replace(p, bid=float(b["bids"][0][0]), ask=float(b["asks"][0][0]))
            why = drop_reason(q, self.rules, now, frozenset())
            if why:
                self.dropped[p.coin] = why
            else:
                out.append(q)
        return out

    async def measure(self, coin: str, price: float, now: datetime) -> tuple[float, float] | None:
        sym = data.symbol(coin, self.quote)
        hour = data.bucket_start(now, "1h")
        cached = self.hourly.get(coin)
        if cached is None or cached[0] != hour:
            since = int((hour - timedelta(days=self.rules.history_days)).timestamp() * 1000)
            raw = await self.ex.fetch_ohlcv(sym, "1h", since=since, limit=self.rules.history_days * 24)
            self.hourly[coin] = (hour, [x for x in raw if data.valid_ohlcv(x) and x[0] < hour.timestamp() * 1000])
        c1m = [x for x in await self.ex.fetch_ohlcv(sym, "1m", limit=61)
               if data.valid_ohlcv(x) and x[0] < data.bucket_start(now, "1m").timestamp() * 1000][-60:]
        return features(self.hourly[coin][1], c1m, price, self.rules.rs_hours)
