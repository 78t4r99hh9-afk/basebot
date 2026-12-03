"""DryBroker (MODE=DRY): fills that are honest, not flattering (page 14).

- Taker style: fills at the real ask (buys) or bid (sells), walking the real book for size, plus the taker fee.
- Maker style (owner's choice C, post-only limits): a resting limit fills only when a real trade prints
  THROUGH its price, not at it, and only as much as traded through. Fee = maker fee. Slippage 0 by definition
  (it fills at its own price), except stops and market orders, which walk the book like a taker.
- Random 200-900 ms delay before each fill. Stops trigger on a real trade at or below the stop price.
It reads the same live feed the agents read. It never sends anything to the exchange.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from agents.flow import Book
from exec.orders import ExecRules, Order, Side

Level = tuple[float, float]


def walk_px(levels: Sequence[Level], qty: float) -> tuple[float, float] | None:
    """(average price, qty filled) walking the book; None if the book is empty."""
    left, cost, got = qty, 0.0, 0.0
    for p, q in levels:
        take = min(q, left)
        cost, got, left = cost + take * p, got + take, left - take
        if left <= 0:
            break
    return (cost / got, got) if got > 0 else None


@dataclass
class DryBroker:
    rules: ExecRules
    book: Callable[[str], Book | None]                  # the live book (BookWatch)
    now: Callable[[], datetime]
    taker_pct: Callable[[], float]
    maker_pct: Callable[[], float]
    cash_usd: float
    mode: str = "DRY"
    rng: random.Random = field(default_factory=random.Random)
    orders: dict[str, Order] = field(default_factory=dict)
    held: dict[str, float] = field(default_factory=dict)
    sleep: Callable[[float], Any] = asyncio.sleep

    async def delay(self) -> None:
        lo, hi = self.rules.delay_ms
        await self.sleep(self.rng.uniform(lo, hi) / 1000)

    # ----- the interface -----

    async def buy(self, coin: str, usd: float, limit_px: float, *, client_id: str, post_only: bool) -> Order:
        qty = usd / limit_px
        b = self.book(coin)
        if post_only and b is not None and limit_px >= b.asks[0][0]:
            return self.put(Order(client_id, coin, "buy", "limit", qty, limit_px, "rejected", ts=self.now(),
                                  why="post-only would cross the ask"))
        o = self.put(Order(client_id, coin, "buy", "limit", qty, limit_px, ts=self.now()))
        if not post_only:
            await self.delay()
            return self.take(o, self.book(coin), limit=limit_px)
        return o

    async def sell(self, coin: str, qty: float, limit_px: float, *, client_id: str, post_only: bool = False) -> Order:
        o = self.put(Order(client_id, coin, "sell", "limit", qty, limit_px, ts=self.now()))
        if not post_only:
            await self.delay()
            return self.take(o, self.book(coin), limit=limit_px)
        return o

    async def stop(self, coin: str, qty: float, px: float, *, client_id: str) -> Order:
        b = self.book(coin)
        if b is not None and px >= b.bids[0][0]:
            return self.put(Order(client_id, coin, "sell", "stop", qty, px, "rejected", ts=self.now(),
                                  why="stop at or above the bid"))
        return self.put(Order(client_id, coin, "sell", "stop", qty, px, ts=self.now()))

    async def market_sell(self, coin: str, qty: float, *, client_id: str) -> Order:
        o = self.put(Order(client_id, coin, "sell", "market", qty, None, ts=self.now()))
        await self.delay()
        return self.take(o, self.book(coin), limit=None)

    async def cancel(self, order_id: str) -> Order:
        o = self.orders[order_id]
        if o.done:
            return o
        return self.put(replace(o, status="cancelled" if o.filled == 0 else "partial-cancelled"))

    async def status(self, order_id: str) -> Order:
        return self.orders[order_id]

    async def balance(self) -> dict[str, float]:
        return {"USD": self.cash_usd, **{c: q for c, q in self.held.items() if q > 0}}

    async def open_orders(self) -> list[Order]:
        return [o for o in self.orders.values() if o.status in ("open", "partial")]

    async def cancel_all(self) -> int:
        live = await self.open_orders()
        for o in live:
            await self.cancel(o.id)
        return len(live)

    async def close_all_market(self) -> list[str]:
        out = []
        for coin, q in list(self.held.items()):
            if q > 0:
                await self.market_sell(coin, q, client_id=f"kill-{coin}-{len(self.orders) + 1}")
                out.append(coin)
        return out

    # ----- fills -----

    def on_trade(self, coin: str, px: float, qty: float, now: datetime) -> list[Order]:
        """Every real trade: resting limits it trades THROUGH fill (as much as traded), stops it reaches trigger."""
        out = []
        for o in list(self.orders.values()):
            if o.coin != coin or o.status not in ("open", "partial"):
                continue
            if o.kind == "stop" and px <= (o.px or 0):
                out.append(self.take(self.put(replace(o, status="triggered")), self.book(coin), limit=None))
            elif o.kind == "limit" and ((o.side == "buy" and px < (o.px or 0)) or
                                        (o.side == "sell" and px > (o.px or float("inf")))):
                out.append(self.rest_fill(o, qty))
        return out

    def rest_fill(self, o: Order, traded: float) -> Order:
        add = min(o.qty - o.filled, traded)
        filled = o.filled + add
        fee = add * (o.px or 0) * self.maker_pct() / 100
        self.settle(o.coin, o.side, add, add * (o.px or 0), fee)
        return self.put(replace(o, filled=filled, avg_px=o.px or 0, fee_usd=o.fee_usd + fee, slip_pct=0.0,
                                status="filled" if filled >= o.qty * (1 - 1e-9) else "partial"))

    def take(self, o: Order, b: Book | None, *, limit: float | None) -> Order:
        """Cross the spread: walk the real book for size (limit caps the walk), taker fee."""
        if b is None:
            return self.put(replace(o, status="rejected", why="no book"))
        levels = b.asks if o.side == "buy" else b.bids
        if limit is not None:
            levels = tuple(lv for lv in levels if (lv[0] <= limit if o.side == "buy" else lv[0] >= limit))
        got = walk_px(levels, o.qty - o.filled)
        if got is None:
            return self.put(replace(o, status="open" if o.kind == "limit" else "rejected", why="nothing to take"))
        avg, qty = got
        best = (b.asks if o.side == "buy" else b.bids)[0][0]
        slip = (avg / best - 1) * 100 * (1 if o.side == "buy" else -1)
        fee = qty * avg * self.taker_pct() / 100
        self.settle(o.coin, o.side, qty, qty * avg, fee)
        filled = o.filled + qty
        return self.put(replace(o, filled=filled, avg_px=avg, fee_usd=o.fee_usd + fee, slip_pct=round(slip, 4),
                                status="filled" if filled >= o.qty * (1 - 1e-9) else "partial"))

    def settle(self, coin: str, side: Side, qty: float, usd: float, fee: float) -> None:
        sign = 1 if side == "buy" else -1
        self.held[coin] = self.held.get(coin, 0.0) + sign * qty
        self.cash_usd += -sign * usd - fee

    def put(self, o: Order) -> Order:
        self.orders[o.id] = o
        return o


def held_value(held: Mapping[str, float], px: Mapping[str, float]) -> float:
    return sum(q * px.get(c, 0.0) for c, q in held.items())
