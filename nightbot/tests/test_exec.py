"""Page 14 execution: same decisions on Dry and mocked Live, a rejected stop closes the position, duplicate client
ids are refused, honest dry fills, safety checks, precision, reconcile."""

from __future__ import annotations

import ast
import asyncio
import random
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from agents.base import Vote
from agents.flow import Book
from conftest import T0
from core import db
from core.config import Config
from core.loop import Decision
from exec import Executor, start_checks
from exec.dry import DryBroker
from exec.live import LiveBroker
from exec.orders import (
    ClientIds,
    DuplicateClientId,
    ExecRules,
    Order,
    OrderRefused,
    Precision,
    check_order,
    down,
    log_line,
    reconcile,
)

ROOT = Path(__file__).resolve().parent.parent
BOOK = Book(((99.98, 50.0), (99.9, 100.0)), ((100.02, 5.0), (100.1, 100.0)), T0)
PREC = Precision(0.01, 0.001, 0.001, 1.0)


def rules(cfg: Config, **kw: Any) -> ExecRules:
    return replace(ExecRules.from_config(cfg), **kw)


async def no_sleep(_: float) -> None:
    await asyncio.sleep(0)


def dry(cfg: Config, style: str = "maker", book: Book | None = BOOK) -> DryBroker:
    return DryBroker(rules(cfg, style=style), lambda c: book, lambda: T0, lambda: 0.6, lambda: 0.4, 10_000.0,
                     rng=random.Random(1), sleep=no_sleep)


def decision(size: float = 1000.0, stop: float = 97.0) -> Decision:
    risk = Vote("09 Risk", "XYZ", "buy", 1.0, False, ("ok",), 0.0, levels={"stop": stop, "size_usd": size})
    return Decision("XYZ", "BUY", 0.9, size, "A-break", (risk,))


def executor(cfg: Config, broker: Any, con: Any = None, **kw: Any) -> Executor:
    return Executor(con or db.connect(":memory:"), broker.rules, broker, lambda: T0, lambda: "2026-11-30",
                    kw.pop("push", lambda k, t: None), lambda: 10_000.0, lambda c: 100.0, lambda c: BOOK,
                    lambda c: PREC, "DRY", 1.2, mode=lambda: "DRY", sleep=no_sleep, **kw)


def test_duplicate_client_id_is_refused() -> None:
    ids = ClientIds(db.connect(":memory:"))
    cid = ids.new("2026-11-30", "XYZ", "e0")
    assert cid == "n1130-XYZ-e0-1"
    ids.claim(cid)
    with pytest.raises(DuplicateClientId):
        ids.claim(cid)


def test_maker_limit_fills_only_when_price_trades_through(cfg: Config) -> None:
    b = dry(cfg)
    o = asyncio.run(b.buy("XYZ", 999.8, 99.98, client_id="a", post_only=True))
    assert o.status == "open"
    b.on_trade("XYZ", 99.98, 100, T0)                                 # touches: no fill
    assert b.orders["a"].filled == 0
    b.on_trade("XYZ", 99.97, 4, T0)                                   # through, 4 traded: 4 filled
    assert b.orders["a"].filled == 4 and b.orders["a"].status == "partial"
    b.on_trade("XYZ", 99.96, 100, T0)
    o = b.orders["a"]
    assert o.status == "filled" and o.avg_px == 99.98 and o.fee_usd == pytest.approx(999.8 * 0.4 / 100)
    assert asyncio.run(b.buy("XYZ", 100, 100.05, client_id="b", post_only=True)).status == "rejected"


def test_taker_fill_walks_the_real_book_with_taker_fee(cfg: Config) -> None:
    b = dry(cfg, style="taker")
    o = asyncio.run(b.buy("XYZ", 1501.0, 100.1, client_id="t", post_only=False))
    qty = 1501.0 / 100.1
    avg = (5 * 100.02 + (qty - 5) * 100.1) / qty
    assert o.status == "filled" and o.avg_px == pytest.approx(avg)
    assert o.slip_pct == pytest.approx((avg / 100.02 - 1) * 100, abs=1e-4)
    assert o.fee_usd == pytest.approx(qty * avg * 0.6 / 100)


def test_rejected_stop_closes_the_position_at_market_and_pushes(cfg: Config) -> None:
    pushed: list[str] = []
    b = dry(cfg)
    ex = executor(cfg, b, push=lambda k, t: pushed.append(t))

    async def run() -> Order | None:
        task = asyncio.create_task(ex.entry(decision(stop=99.99), {"stop": 99.99}, T0))   # stop above the bid
        await asyncio.sleep(0)
        b.on_trade("XYZ", 99.9, 1000, T0)
        return await task

    filled = asyncio.run(run())
    assert filled is not None and filled.status == "filled"
    pos = ex.con.execute("SELECT closed, exit_why FROM positions").fetchone()
    assert pos[0] is not None and pos[1] == "stop rejected: closed at market"
    assert b.held["XYZ"] == pytest.approx(0) and pushed and pushed[0].startswith("STOP REJECTED XYZ")
    assert [line.split()[0] for line in ex.lines] == ["ORDER", "FILL", "STOP", "FILL"]


def test_entry_retries_once_then_skips(cfg: Config) -> None:
    ex = executor(cfg, dry(cfg))
    assert asyncio.run(ex.entry(decision(), {"stop": 97.0}, T0)) is None
    sent = [line for line in ex.lines if line.startswith("ORDER XYZ BUY")]
    assert len(sent) == 2 and ex.lines[-1].endswith("skip")


def test_fill_then_stop_on_the_exchange_sized_for_what_filled(cfg: Config) -> None:
    b = dry(cfg)
    ex = executor(cfg, b)

    async def run() -> Order | None:
        task = asyncio.create_task(ex.entry(decision(), {"stop": 97.0}, T0))
        await asyncio.sleep(0)
        b.on_trade("XYZ", 99.97, 7.0, T0)                              # 70% of the 10.002 ordered
        return await task

    o = asyncio.run(run())
    assert o is not None and o.status == "partial-cancelled"          # the rest cancelled after 20 s
    stop = next(x for x in b.orders.values() if x.kind == "stop")
    assert stop.qty == pytest.approx(7.0) and stop.px == 97.0 and stop.status == "open"
    row = ex.con.execute("SELECT qty, stop, atr FROM positions WHERE closed IS NULL").fetchone()
    assert row[0] == pytest.approx(7.0) and row[1] == 97.0 and row[2] == pytest.approx((99.98 - 97) / 1.2)


@pytest.mark.parametrize(("kw", "why"), [
    ({"mode": "PAUSED"}, "MODE is PAUSED"),
    ({"mode": "LIVE"}, "MODE changed"),
    ({"coin": "ABC"}, "doesn't match"),
    ({"usd": 1500.0}, "over the decision"),
    ({"usd": 1300.0, "dec_size": 1300.0}, "over 12% of equity"),
    ({"px": 101.5}, "from the last trade"),
])
def test_safety_checks_refuse(cfg: Config, kw: dict[str, Any], why: str) -> None:
    args: dict[str, Any] = {"coin": "XYZ", "side": "buy", "usd": 1000.0, "px": 100.0, "equity": 10_000.0,
                            "last_trade": 100.0, "mode": "DRY", "expected_mode": "DRY"}
    size = kw.pop("dec_size", 1000.0)
    args.update(kw)
    with pytest.raises(OrderRefused, match=why):
        check_order(decision={"coin": "XYZ", "side": "buy", "size_usd": size}, r=rules(cfg), **args)


def test_precision_rounds_down_never_up() -> None:
    assert down(0.18329, 0.0001) == 0.1832 and down(4148.9999, 1) == 4148 and down(0.3, 0.1) == 0.3
    assert PREC.qty(1.23456) == 1.234 and PREC.price(99.999) == 99.99


def test_order_log_lines_match_the_page() -> None:
    o = Order("n1130-XYZ-e0-1", "XYZ", "buy", "limit", 4148, 0.1832, ts=T0)
    assert log_line(o, usd=760) == "ORDER XYZ BUY lim 0.1832 $760 id n1130-XYZ-e0-1 sent"
    f = replace(o, status="filled", filled=4148, avg_px=0.1831, fee_usd=0.76, slip_pct=0.02)
    assert log_line(f) == "FILL XYZ 4,148 @0.1831 fee $0.76 slip 0.02%"
    s = Order("n1130-XYZ-s-2", "XYZ", "sell", "stop", 4148, 0.1756)
    assert log_line(s) == "STOP XYZ 0.1756 id n1130-XYZ-s-2 live"


def test_reconcile_flags_mismatch_but_ignores_the_owners_coins(cfg: Config) -> None:
    con = db.connect(":memory:")
    con.execute("INSERT INTO positions (id, coin, qty, closed) VALUES ('p', 'XYZ', 10, NULL)")
    con.execute("INSERT INTO orders (id, coin, status) VALUES ('s1', 'XYZ', 'open')")
    stop = Order("s1", "XYZ", "sell", "stop", 10, 97)
    assert reconcile({"XYZ": 10, "BTC": 2.5}, [stop], con, {"XYZ": PREC}) is None        # BTC: owner's, ignored
    assert reconcile({"XYZ": 12}, [stop], con, {"XYZ": PREC}) is None                    # owner holds more: fine
    m = reconcile({"XYZ": 4}, [], con, {"XYZ": PREC})
    assert m is not None and m.text() == "exchange: XYZ 4 | db: XYZ 10, order s1"


class FakeCcxt:
    """A mocked exchange for LiveBroker: fills every limit at its price, refuses duplicate client ids."""

    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = {}
        self.cids: set[str] = set()
        self.calls: list[str] = []

    async def create_order(self, sym: str, kind: str, side: str, qty: float, px: float | None,  # noqa: PLR0917
                           params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(f"{kind} {side} {sym}")
        cid = params["clientOrderId"]
        if cid in self.cids:
            raise RuntimeError("duplicate client order id")
        self.cids.add(cid)
        stop = params.get("stopPrice")
        raw = {"id": f"x{len(self.orders)}", "clientOrderId": cid, "symbol": sym, "side": side, "type": kind,
               "amount": qty, "price": px, "stopPrice": stop, "status": "open" if stop else "closed",
               "filled": 0 if stop else qty, "average": px or 100.0, "fee": {"cost": 0.1}}
        self.orders[raw["id"]] = raw
        return raw

    async def fetch_order(self, eid: str, sym: str) -> dict[str, Any]:
        return self.orders[eid]

    async def cancel_order(self, eid: str, sym: str) -> None:
        self.orders[eid]["status"] = "canceled"

    async def fetch_balance(self) -> dict[str, Any]:
        return {"total": {"USD": 10_000.0}}

    async def fetch_open_orders(self) -> list[dict[str, Any]]:
        return [o for o in self.orders.values() if o["status"] == "open"]

    async def fetch_time(self) -> int:
        return int(T0.timestamp() * 1000)


def test_same_decisions_on_dry_and_mocked_live(cfg: Config) -> None:
    """The Chief and the loop never see the broker: the same night gives the same decisions on both."""
    from test_chief import NAMES, TREND, chief  # noqa: PLC0415

    def night(broker: Any, tmp: Path) -> list[tuple[str, Any, float]]:
        c = chief(cfg, tmp)
        out = []
        for i, (coin, score) in enumerate([("XYZ", 0.9), ("ABC", 0.5), ("DEF", 0.75), ("XYZ", 0.95)]):
            vs = [Vote(n, coin, "buy", 1.0 if a == "09" else score, False, ("r",), 0.0,
                       levels={"size_usd": 900.0, "stop_pct": 3.0, "stop": 97.0} if a == "09" else {})
                  for a, n in NAMES.items()]
            d = c.decide(coin, vs, TREND, T0 + timedelta(minutes=i))
            out.append((d.coin, d.action, d.size_usd))
        return out

    dry_run = night(dry(cfg), Path(__import__("tempfile").mkdtemp()))
    live = LiveBroker(FakeCcxt(), rules(cfg), "USD", lambda: T0, lambda c: PREC)
    live_run = night(live, Path(__import__("tempfile").mkdtemp()))
    assert dry_run == live_run and [a for _, a, _ in dry_run] == ["BUY", "SKIP", "BUY", "BUY"]


def test_live_broker_sends_post_only_with_client_id_and_stop_limit(cfg: Config) -> None:
    ccxt = FakeCcxt()
    live = LiveBroker(ccxt, rules(cfg), "USD", lambda: T0, lambda c: PREC)
    o = asyncio.run(live.buy("XYZ", 1000, 99.98, client_id="n1-XYZ-e0-1", post_only=True))
    assert o.status == "filled" and o.qty == 10.002 and o.mode == "LIVE"
    st = asyncio.run(live.stop("XYZ", 10.002, 97.0, client_id="n1-XYZ-s-2"))
    assert st.kind == "stop" and st.status == "open"
    with pytest.raises(RuntimeError, match="duplicate"):
        asyncio.run(live.buy("XYZ", 1000, 99.98, client_id="n1-XYZ-e0-1", post_only=True))
    assert asyncio.run(live.cancel_all()) == 1


def test_start_checks_refuse_on_clock_skew_and_missing_precision() -> None:
    ccxt = FakeCcxt()
    ok = asyncio.run(start_checks(ccxt, mode="DRY", max_skew_s=1, now=T0, coins=["XYZ"], precision=lambda c: PREC))
    assert ok == []
    bad = asyncio.run(start_checks(ccxt, mode="DRY", max_skew_s=1, now=T0 + timedelta(seconds=2), coins=["XYZ"],
                                   precision=lambda c: None))
    assert len(bad) == 2 and bad[0].startswith("clock off by 2.00 s")


def test_exec_code_can_never_move_funds() -> None:
    """Never withdraw, transfer, convert or bridge: no such call anywhere in the desk's code."""
    banned = ("withdraw", "transfer", "convert", "bridge", "deposit")
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts or "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute):
                assert not any(b in node.attr.lower() for b in banned), f"{path}: {node.attr}"


def test_owner_skip_blocks_entries_until_morning(cfg: Config) -> None:
    ex = executor(cfg, dry(cfg))
    ex.skips["XYZ"] = T0 + timedelta(hours=8)

    async def run() -> bool:
        return ex.enter(decision(), T0)

    assert asyncio.run(run()) is False
    ex.skips["XYZ"] = T0 - timedelta(minutes=1)

    async def later() -> bool:
        ok = ex.enter(decision(), T0)
        for t in list(ex.tasks):
            t.cancel()
        return ok

    assert asyncio.run(later()) is True
