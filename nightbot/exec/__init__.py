"""Execution (page 14): how a decision becomes an order. DryBroker and LiveBroker behind one interface; agents and
the Chief never know which one is running. Only the last line changes.

Entry (owner's choice C, maker): post-only limit at the best bid for entry_tif_s; not filled: cancel, re-check the
book, retry once at the new best bid; still not filled: skip. Taker style (the page as written): limit at ask +
entry_offset_pct, retry once at ask + retry_offset_pct. A partial fill over partial_keep_pct is kept. The protective
stop goes on the exchange within stop_after_fill_s of the fill, sized for what filled.
A rejected stop: close at market and push. A position without a stop must not exist.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

import structlog

from agents.flow import Book
from core import config, db
from core.loop import Decision
from exec.orders import (
    Broker,
    ClientIds,
    DuplicateClientId,
    ExecRules,
    Order,
    OrderRefused,
    Precision,
    check_order,
    log_line,
    reconcile,
    save,
)

log = structlog.get_logger(agent="14 Exec")


@dataclass
class Executor:
    con: sqlite3.Connection
    rules: ExecRules
    broker: Broker
    now: Callable[[], datetime]
    night: Callable[[], str]
    push: Callable[[str, str], None]
    equity: Callable[[], float]
    last_px: Callable[[str], float | None]
    book: Callable[[str], Book | None]
    precision: Callable[[str], Precision | None]
    expected_mode: str
    stop_atr: float
    mode: Callable[[], str] = lambda: config.env("MODE")
    sleep: Callable[[float], Any] = asyncio.sleep
    ids: ClientIds = field(init=False)
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    paused: str | None = None
    reentry: Callable[[str, datetime], str | None] = lambda coin, now: None
    skips: dict[str, datetime] = field(default_factory=dict)          # /skip XYZ: no entries until then
    allow: Callable[[str, datetime], str | None] = lambda coin, now: None   # LIVE: autonomy level and stage (p19)
    lines: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ids = ClientIds(self.con)

    def say(self, line: str) -> None:
        self.lines.append(line)
        log.info(line)

    # ----- the loop calls this (sync): checks now, sends in the background -----

    def enter(self, d: Decision, now: datetime) -> bool:
        if self.paused:
            log.warning("entry refused: reconcile mismatch, waiting for /resume", coin=d.coin)
            return False
        if d.coin in self.skips and now < self.skips[d.coin]:
            log.warning(f"ORDER {d.coin} BUY refused: the owner said /skip {d.coin}")
            return False
        for why in (self.reentry(d.coin, now), self.allow(d.coin, now)):
            if why is not None:
                log.warning(f"ORDER {d.coin} BUY refused: {why}")
                return False
        risk = next((v for v in d.votes if v.agent.startswith("09")), None)
        b = self.book(d.coin)
        if risk is None or b is None:
            log.warning("entry refused", coin=d.coin, why="no risk vote" if risk is None else "no live book")
            return False
        px = self.entry_price(b, retry=False)
        try:
            check_order(coin=d.coin, side="buy", usd=d.size_usd, px=px, decision={"coin": d.coin, "side": "buy",
                        "size_usd": d.size_usd}, equity=self.equity(), last_trade=self.last_px(d.coin),
                        mode=self.mode(), expected_mode=self.expected_mode, r=self.rules)
        except OrderRefused as err:
            log.warning(f"ORDER {d.coin} BUY refused: {err}")
            return False
        task = asyncio.get_running_loop().create_task(self.entry(d, risk.levels, now))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return True

    def entry_price(self, b: Book, *, retry: bool) -> float:
        if self.rules.style == "maker":
            return b.bids[0][0]                                           # join the bid, never cross
        off = self.rules.retry_offset if retry else self.rules.offset
        return b.asks[0][0] * (1 + off / 100)

    async def entry(self, d: Decision, risk: Mapping[str, Any], now: datetime) -> Order | None:
        """Place, wait, retry once, protect. Returns the filled entry order, or None (skipped)."""
        filled: Order | None = None
        for attempt in range(2):
            b = self.book(d.coin)
            if b is None:
                break
            px = self.round_px(d.coin, self.entry_price(b, retry=attempt == 1))
            o = await self.place_buy(d, px, attempt)
            if o is None:
                return None
            o = await self.wait_fill(o)
            if o.status == "filled" or (o.filled >= o.qty * self.rules.partial_keep / 100):
                filled = o
                break
            if o.filled > 0:                                              # a small partial: still protect it
                filled = o
                break
            self.say(f"ORDER {d.coin} not filled in {self.rules.tif_s:g} s: "
                     + ("retry once" if attempt == 0 else "skip"))
        if filled is None:
            return None
        if filled.status != "filled":
            self.say(f"ORDER {d.coin} partial {filled.filled / filled.qty * 100:.0f}% kept: stop sized for "
                     f"{filled.filled:g}")
        await self.protect(d, filled, risk)
        return filled

    def round_px(self, coin: str, px: float) -> float:
        p = self.precision(coin)
        return p.price(px) if p else px

    async def place_buy(self, d: Decision, px: float, attempt: int) -> Order | None:
        cid = self.ids.new(self.night(), d.coin, f"e{attempt}")
        try:
            self.ids.claim(cid)
        except DuplicateClientId:
            log.error("duplicate client id refused", id=cid)
            return None
        usd = d.size_usd
        p = self.precision(d.coin)
        if p is not None:
            qty = p.qty(usd / px)
            if qty < p.min_qty or qty * px < p.min_usd:
                log.warning(f"ORDER {d.coin} under the exchange minimum: skip", qty=qty, usd=qty * px)
                return None
            usd = qty * px
        o = await self.broker.buy(d.coin, usd, px, client_id=cid, post_only=self.rules.style == "maker")
        o = replace(o, ts=o.ts or self.now(), mode=self.broker.mode)
        save(self.con, o)
        self.say(log_line(o, usd=usd))
        return o

    async def wait_fill(self, o: Order) -> Order:
        waited = 0.0
        step = min(self.rules.tif_s, 1)
        while not o.done and o.status != "filled" and waited < self.rules.tif_s:
            await self.sleep(step)
            waited += step
            o = await self.broker.status(o.id)
        if not o.done:
            o = await self.broker.cancel(o.id)
        save(self.con, o)
        if o.filled > 0:
            self.say(log_line(replace(o, status="filled" if o.filled >= o.qty * (1 - 1e-9) else "partial")))
        return o

    async def protect(self, d: Decision, o: Order, risk: Mapping[str, Any]) -> None:
        """Stop on the exchange within 1 s, sized for what filled. Rejected: close at market, push."""
        stop_px = self.round_px(d.coin, float(risk["stop"]))
        cid = self.ids.new(self.night(), d.coin, "s")
        self.ids.claim(cid)
        st = await asyncio.wait_for(self.broker.stop(d.coin, o.filled, stop_px, client_id=cid),
                                    self.rules.stop_after_s * 5)
        st = replace(st, ts=st.ts or self.now(), mode=self.broker.mode)
        save(self.con, st)
        self.say(log_line(st))
        atr = (o.avg_px - float(risk["stop"])) / self.stop_atr if self.stop_atr else 0.0
        pid = f"{self.night()}-{d.coin}-{o.id}"
        planned_qty = float(risk.get("qty") or 0)
        risk_usd = float(risk.get("risk_usd") or 0) * (o.filled / planned_qty if planned_qty else 1.0)
        self.con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, stop_id, fees_usd, night, atr, "
                         "risk_usd) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (pid, d.coin, o.avg_px, o.filled, stop_px, db.iso(self.now()), st.id, o.fee_usd,
                          self.night(), atr, risk_usd))
        if st.status != "rejected":
            from report.push import entry_text  # noqa: PLC0415
            self.push("entry", entry_text(d.coin, o.filled * o.avg_px, d.wscore,
                                          (o.avg_px - stop_px) / o.avg_px * 100 if o.avg_px else 0.0))
        if st.status == "rejected":
            cid2 = self.ids.new(self.night(), d.coin, "x")
            self.ids.claim(cid2)
            out = await self.broker.market_sell(d.coin, o.filled, client_id=cid2)
            out = replace(out, ts=out.ts or self.now(), mode=self.broker.mode, why="stop rejected")
            save(self.con, out)
            self.say(log_line(out))
            self.con.execute("UPDATE positions SET closed=?, exit_px=?, exit_why=? WHERE id=?",
                             (db.iso(self.now()), out.avg_px, "stop rejected: closed at market", pid))
            self.push("problem", f"STOP REJECTED {d.coin} ({st.why or 'exchange said no'}): closed at market "
                                 f"@{out.avg_px:.6g}")

    # ----- kill switch (page 12): the Flattener -----

    async def cancel_all(self) -> int:
        live = await self.broker.open_orders()
        for o in live:
            save(self.con, await self.broker.cancel(o.id))
        return len(live)

    async def close_all_market(self) -> list[str]:
        """Only the desk's own open positions (db), never the owner's coins."""
        rows = self.con.execute("SELECT id, coin, qty FROM positions WHERE closed IS NULL").fetchall()
        out = []
        for pid, coin, qty in rows:
            cid = self.ids.new(self.night(), coin, "k")
            self.ids.claim(cid)
            o = await self.broker.market_sell(coin, qty, client_id=cid)
            o = replace(o, ts=o.ts or self.now(), mode=self.broker.mode, why="kill switch")
            save(self.con, o)
            self.con.execute("UPDATE positions SET closed=?, exit_px=?, exit_why=? WHERE id=?",
                             (db.iso(self.now()), o.avg_px, "kill switch", pid))
            out.append(coin)
        return out

    # ----- reconcile every 2 min -----

    async def reconcile_once(self) -> str | None:
        bal, orders = await self.broker.balance(), await self.broker.open_orders()
        coins = {c for (c,) in self.con.execute("SELECT DISTINCT coin FROM positions WHERE closed IS NULL")}
        prec = {c: p for c in coins if (p := self.precision(c)) is not None}
        m = reconcile(bal, orders, self.con, prec)
        if m is None:
            return None
        self.paused = m.text()
        self.push("problem", f"RECONCILE MISMATCH, new entries stopped until /resume. {m.text()}")
        log.error("reconcile mismatch", exchange=m.exchange, db=m.db)
        return self.paused

    def resume(self) -> None:
        """Owner only (/resume). Never "fixes" a mismatch by trading."""
        self.paused = None


async def start_checks(ex: Any, *, mode: str, max_skew_s: float, now: datetime, coins: list[str],
                       precision: Callable[[str], Precision | None]) -> list[str]:
    """Server time vs my clock, precision for every shortlist coin, a balance() call in LIVE (never a test order).
    Returns the problems; any problem = refuse to start."""
    problems = []
    server = await ex.fetch_time()
    skew = abs(server / 1000 - now.timestamp())
    if skew > max_skew_s:
        problems.append(f"clock off by {skew:.2f} s vs the exchange (max {max_skew_s:g} s): fix time sync")
    missing = [c for c in coins if precision(c) is None]
    if missing:
        problems.append(f"no precision/min size for {', '.join(missing)}")
    if mode == "LIVE":
        await ex.fetch_balance()
    return problems
