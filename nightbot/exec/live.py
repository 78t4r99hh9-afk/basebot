"""LiveBroker (MODE=LIVE): the same interface over ccxt Coinbase Advanced Trade. Spot only, no leverage.

Built and tested against a mocked exchange; it is only ever constructed when MODE=LIVE, the page 19 gates have
passed and the owner typed LIVE. Market orders exist only for the kill switch and a failed stop.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from core import data
from exec.orders import ExecRules, Order, Precision, RateLimiter, Side


@dataclass
class LiveBroker:
    ex: Any                                       # ccxt async exchange with keys (trade on, withdraw off)
    rules: ExecRules
    quote: str
    now: Callable[[], datetime]
    precision: Callable[[str], Precision | None]
    mode: str = "LIVE"
    limiter: RateLimiter = field(init=False)
    ids: dict[str, tuple[str, str]] = field(default_factory=dict)     # client id -> (exchange id, symbol)

    def __post_init__(self) -> None:
        self.limiter = RateLimiter(self.rules.max_rps)

    def sym(self, coin: str) -> str:
        return data.symbol(coin, self.quote)

    async def send(self, coin: str, kind: str, side: Side, qty: float, px: float | None, *, cid: str,
                   params: Mapping[str, Any]) -> Order:
        raw = await self.limiter.call(self.ex.create_order, self.sym(coin), kind, side, qty, px,
                                      {"clientOrderId": cid, **params}, retries=self.rules.max_retries)
        self.ids[cid] = (str(raw.get("id")), self.sym(coin))
        return self.to_order(raw, cid, coin, side, "stop" if "stopPrice" in params else kind)

    async def buy(self, coin: str, usd: float, limit_px: float, *, client_id: str, post_only: bool) -> Order:
        p = self.precision(coin)
        qty = p.qty(usd / limit_px) if p else usd / limit_px
        return await self.send(coin, "limit", "buy", qty, limit_px, cid=client_id, params={"postOnly": post_only})

    async def sell(self, coin: str, qty: float, limit_px: float, *, client_id: str) -> Order:
        return await self.send(coin, "limit", "sell", qty, limit_px, cid=client_id, params=
                               {"postOnly": self.rules.style == "maker"})

    async def stop(self, coin: str, qty: float, px: float, *, client_id: str) -> Order:
        """Stop-limit on the exchange: triggers at px, limit max_price_dev % under it so it still fills."""
        p = self.precision(coin)
        limit = px * (1 - self.rules.max_dev / 100)
        limit = p.price(limit) if p else limit
        return await self.send(coin, "limit", "sell", qty, limit, cid=client_id, params=
                               {"stopPrice": px, "stopDirection": "STOP_DIRECTION_STOP_DOWN"})

    async def market_sell(self, coin: str, qty: float, *, client_id: str) -> Order:
        return await self.send(coin, "market", "sell", qty, None, cid=client_id, params={})

    async def cancel(self, order_id: str) -> Order:
        eid, sym = self.ids[order_id]
        await self.limiter.call(self.ex.cancel_order, eid, sym)
        return await self.status(order_id)

    async def status(self, order_id: str) -> Order:
        eid, sym = self.ids[order_id]
        raw = await self.limiter.call(self.ex.fetch_order, eid, sym)
        coin = sym.split("/")[0]
        return self.to_order(raw, order_id, coin, raw.get("side", "buy"), "stop" if raw.get("stopPrice") else
                             str(raw.get("type", "limit")))

    async def balance(self) -> dict[str, float]:
        raw = await self.limiter.call(self.ex.fetch_balance)
        return {c: float(v) for c, v in (raw.get("total") or {}).items() if v}

    async def open_orders(self) -> list[Order]:
        raws = await self.limiter.call(self.ex.fetch_open_orders)
        out = []
        for r in raws:
            cid = str(r.get("clientOrderId") or "")
            if cid:                                          # orders without a desk client id aren't the desk's
                coin = str(r.get("symbol", "/")).split("/")[0]
                self.ids.setdefault(cid, (str(r.get("id")), str(r.get("symbol"))))
                out.append(self.to_order(r, cid, coin, r.get("side", "buy"), str(r.get("type", "limit"))))
        return out

    async def cancel_all(self) -> int:
        live = await self.open_orders()
        for o in live:
            await self.cancel(o.id)
        return len(live)

    async def close_all_market(self) -> list[str]:
        """Only what the desk holds (from the db via the caller's view): never the owner's own coins."""
        return []

    def to_order(self, raw: Mapping[str, Any], cid: str, coin: str, side: Any, kind: str) -> Order:
        status = {"closed": "filled", "canceled": "cancelled", "open": "open", "rejected": "rejected",
                  "expired": "cancelled"}.get(str(raw.get("status")), str(raw.get("status")))
        filled = float(raw.get("filled") or 0)
        if status == "open" and filled > 0:
            status = "partial"
        fee = raw.get("fee") or {}
        return Order(cid, coin, side, kind if kind in ("limit", "stop", "market") else "limit",  # type: ignore[arg-type]
                     float(raw.get("amount") or 0), raw.get("stopPrice") or raw.get("price"), status, filled,
                     float(raw.get("average") or 0), float(fee.get("cost") or 0), 0.0, self.now(), "LIVE",
                     exchange_id=str(raw.get("id")))
