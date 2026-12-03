"""Order safety checks, client ids, precision, rate limits and reconcile (page 14).

Spot only. Nothing in exec/ can withdraw, transfer, convert or bridge: those calls don't exist here (a test
checks the source). Never touches coins the desk didn't buy.
"""

from __future__ import annotations

import asyncio
import math
import sqlite3
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal, Protocol

import structlog

from core import db
from core.clock import perf_ms
from core.config import Config

log = structlog.get_logger(agent="14 Exec")
Side = Literal["buy", "sell"]
Kind = Literal["limit", "stop", "market"]


@dataclass(frozen=True)
class Order:
    id: str                         # client id: night-coin-step-counter
    coin: str
    side: Side
    kind: Kind
    qty: float
    px: float | None                # limit price, or the stop trigger
    status: str = "open"            # open / filled / partial / cancelled / rejected / triggered
    filled: float = 0.0
    avg_px: float = 0.0
    fee_usd: float = 0.0
    slip_pct: float = 0.0           # vs the best price when it was sent (positive = worse for us)
    ts: datetime | None = None
    mode: str = "DRY"
    why: str = ""
    exchange_id: str = ""

    @property
    def done(self) -> bool:
        return self.status in ("filled", "cancelled", "rejected", "partial-cancelled")


class Broker(Protocol):
    """Two brokers, one interface: the desk behaves the same in a dry run and live."""

    mode: str

    async def buy(self, coin: str, usd: float, limit_px: float, *, client_id: str, post_only: bool) -> Order: ...
    async def sell(self, coin: str, qty: float, limit_px: float, *, client_id: str, post_only: bool = False
                   ) -> Order: ...
    async def stop(self, coin: str, qty: float, px: float, *, client_id: str) -> Order: ...
    async def market_sell(self, coin: str, qty: float, *, client_id: str) -> Order: ...   # kill switch, failed stop
    async def cancel(self, order_id: str) -> Order: ...
    async def status(self, order_id: str) -> Order: ...
    async def balance(self) -> dict[str, float]: ...
    async def open_orders(self) -> list[Order]: ...


@dataclass(frozen=True)
class ExecRules:
    style: str
    delay_ms: tuple[int, int]
    offset: float
    tif_s: float
    retry_offset: float
    partial_keep: float
    stop_after_s: float
    max_rps: int
    max_dev: float
    reconcile_min: float
    max_skew_s: float
    max_retries: int
    max_pos_pct: float

    @classmethod
    def from_config(cls, cfg: Config) -> ExecRules:
        g = cfg.get
        lo, hi = g("execution.fill_delay_ms")
        return cls(style=g("execution.order_style"), delay_ms=(lo, hi), offset=g("execution.entry_offset_pct"),
                   tif_s=g("execution.entry_tif_s"), retry_offset=g("execution.retry_offset_pct"),
                   partial_keep=g("execution.partial_keep_pct"), stop_after_s=g("execution.stop_after_fill_s"),
                   max_rps=g("execution.max_rps"), max_dev=g("execution.max_price_dev_pct"),
                   reconcile_min=g("execution.reconcile_every_min"), max_skew_s=g("execution.max_clock_skew_s"),
                   max_retries=g("execution.max_retries_refused"), max_pos_pct=g("risk.max_position_pct"))


# ---------- client ids ----------

@dataclass
class ClientIds:
    """night-coin-step-counter. A duplicate is refused, also across restarts (the orders table remembers)."""

    con: sqlite3.Connection
    used: set[str] = field(default_factory=set)
    counter: int = 0

    def new(self, night: str, coin: str, step: str) -> str:
        self.counter += 1
        return f"n{night.replace('-', '')[-4:]}-{coin}-{step}-{self.counter}"

    def claim(self, cid: str) -> None:
        seen = self.con.execute("SELECT 1 FROM orders WHERE id=?", (cid,)).fetchone()
        if cid in self.used or seen:
            raise DuplicateClientId(cid)
        self.used.add(cid)


class DuplicateClientId(ValueError):
    pass


class OrderRefused(RuntimeError):
    pass


# ---------- precision ----------

@dataclass(frozen=True)
class Precision:
    price_step: float
    qty_step: float
    min_qty: float
    min_usd: float

    @classmethod
    def load(cls, con: sqlite3.Connection, coin: str) -> Precision | None:
        row = con.execute("SELECT price_step, qty_step, min_qty, min_usd FROM symbols WHERE coin=?", (coin,)).fetchone()
        if not row or not row[0] or not row[1]:
            return None
        return cls(float(row[0]), float(row[1]), float(row[2] or 0), float(row[3] or 0))

    def price(self, px: float) -> float:
        return down(px, self.price_step)

    def qty(self, q: float) -> float:
        return down(q, self.qty_step)


def down(x: float, step: float) -> float:
    """Round down to the exchange's tick or lot, never up (and never a float hair over)."""
    n = math.floor(x / step + 1e-9)
    decimals = max(0, -math.floor(math.log10(step))) if step < 1 else 0
    return round(n * step, decimals + 2)


# ---------- safety in every order ----------

def check_order(*, coin: str, side: Side, usd: float, px: float, decision: Mapping[str, Any] | None,
                equity: float, last_trade: float | None, mode: str, expected_mode: str, r: ExecRules) -> None:
    """Raises OrderRefused with the reason; the caller logs it. Nothing is ever sent after a refusal."""
    if mode not in ("DRY", "LIVE"):
        raise OrderRefused(f"MODE is {mode or 'empty'}: no orders")
    if mode != expected_mode:
        raise OrderRefused(f"MODE changed to {mode} mid-run (desk started as {expected_mode}): restart the desk")
    if decision is None:
        raise OrderRefused("no decision record for this order")
    if decision.get("coin") != coin or decision.get("side", "buy") != side:
        raise OrderRefused(f"order {side} {coin} doesn't match the decision {decision.get('side', 'buy')} "
                           f"{decision.get('coin')}")
    if side == "buy" and usd > float(decision.get("size_usd", 0)) * (1 + 1e-9):
        raise OrderRefused(f"size ${usd:,.2f} over the decision's ${decision.get('size_usd', 0):,.2f}")
    if side == "buy" and equity > 0 and usd > equity * r.max_pos_pct / 100 * (1 + 1e-9):
        raise OrderRefused(f"size ${usd:,.2f} over {r.max_pos_pct:g}% of equity ${equity:,.2f}")
    if last_trade is None:
        raise OrderRefused("no last trade price to check against")
    dev = abs(px / last_trade - 1) * 100
    if dev > r.max_dev:
        raise OrderRefused(f"price {px:g} is {dev:.2f}% from the last trade {last_trade:g} (max {r.max_dev:g}%)")


# ---------- rate limits ----------

@dataclass
class RateLimiter:
    """Max N requests per second across the desk; on 429 back off (1, 2, 4... s), retry a refused call once."""

    rps: int
    sent: deque[float] = field(default_factory=deque)
    backoff_s: float = 0.0

    async def wait(self) -> None:
        while True:
            now = perf_ms() / 1000
            while self.sent and now - self.sent[0] >= 1:
                self.sent.popleft()
            if len(self.sent) < self.rps:
                self.sent.append(now)
                return
            await asyncio.sleep(1 - (now - self.sent[0]))

    async def call(self, fn: Any, *args: Any, retries: int = 1, **kw: Any) -> Any:
        tries = 0
        while True:
            await self.wait()
            if self.backoff_s:
                await asyncio.sleep(self.backoff_s)
            try:
                out = await fn(*args, **kw)
                self.backoff_s = 0.0
                return out
            except Exception as err:
                if not is_429(err) or tries >= retries:
                    raise
                tries += 1
                self.backoff_s = min(max(self.backoff_s * 2, 1.0), 30.0)
                log.warning("429 from the exchange: backing off", seconds=self.backoff_s)


def is_429(err: Exception) -> bool:
    name = type(err).__name__
    return name in ("RateLimitExceeded", "DDoSProtection") or "429" in str(err)


# ---------- records ----------

def save(con: sqlite3.Connection, o: Order) -> None:
    con.execute("INSERT INTO orders (id, ts, coin, side, qty, px, status, mode, kind, filled, avg_px, fee_usd, "
                "slip_pct, why, exchange_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "status=excluded.status, filled=excluded.filled, avg_px=excluded.avg_px, fee_usd=excluded.fee_usd, "
                "slip_pct=excluded.slip_pct, why=excluded.why, exchange_id=excluded.exchange_id",
                (o.id, db.iso(o.ts) if o.ts else None, o.coin, o.side, o.qty, o.px, o.status, o.mode, o.kind,
                 o.filled, o.avg_px, o.fee_usd, o.slip_pct, o.why, o.exchange_id))


def log_line(o: Order, *, usd: float | None = None) -> str:
    """[02:31:04] ORDER XYZ BUY lim 0.1832 $760 id n30-XYZ-14-1 sent / FILL XYZ 4,148 @0.1831 fee $0.76 slip 0.02%"""
    if o.status in ("filled", "partial") and o.kind != "stop":
        return (f"FILL {o.coin} {o.filled:,.6g} @{o.avg_px:.6g} fee ${o.fee_usd:,.2f} slip {o.slip_pct:.2f}%"
                + (" (partial)" if o.status == "partial" else ""))
    if o.kind == "stop":
        return f"STOP {o.coin} {o.px:.6g} id {o.id} {'live' if o.status == 'open' else o.status}"
    what = "lim" if o.kind == "limit" else "mkt"
    money = f" ${usd:,.0f}" if usd else ""
    px = f" {o.px:.6g}" if o.px else ""
    return f"ORDER {o.coin} {o.side.upper()} {what}{px}{money} id {o.id} {o.status if o.status != 'open' else 'sent'}"


# ---------- reconcile ----------

@dataclass(frozen=True)
class Mismatch:
    exchange: list[str]
    db: list[str]

    def text(self) -> str:
        return f"exchange: {', '.join(self.exchange) or 'nothing'} | db: {', '.join(self.db) or 'nothing'}"


def reconcile(balances: Mapping[str, float], open_orders: Sequence[Order], con: sqlite3.Connection,
              precision: Mapping[str, Precision]) -> Mismatch | None:
    """Exchange positions and open orders vs the db. Coins the desk never bought are not the desk's business:
    only coins with a desk position or a desk order are compared."""
    pos = {c: q for c, q in con.execute("SELECT coin, SUM(qty) FROM positions WHERE closed IS NULL GROUP BY coin")}
    orders = {i for (i,) in con.execute("SELECT id FROM orders WHERE status IN ('open', 'partial')")}
    ex_pos, db_pos = [], []
    for coin, q in pos.items():
        held = balances.get(coin, 0.0)
        step = precision[coin].qty_step if coin in precision else 0.0
        if abs(held - q) > max(step, 1e-12) and held < q:          # the owner may hold more of a coin: fine
            ex_pos.append(f"{coin} {held:g}")
            db_pos.append(f"{coin} {q:g}")
    ex_ids = {o.id for o in open_orders}
    ex_only, db_only = sorted(ex_ids - orders), sorted(orders - ex_ids)
    if not (ex_pos or ex_only or db_only):
        return None
    return Mismatch(ex_pos + [f"order {i}" for i in ex_only], db_pos + [f"order {i}" for i in db_only])


def opened(o: Order, *, ts: datetime) -> Order:
    return replace(o, ts=ts)
