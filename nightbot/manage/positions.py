"""Step 15: position state and exit signals. Step 6 adds the exit flags other agents raise (whale dump)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

import structlog

log = structlog.get_logger(agent="10 Positions")


@dataclass(frozen=True)
class ExitFlag:
    coin: str
    reason: str
    ts: datetime


@dataclass
class ExitFlags:
    """Exit requests waiting for position management. The newest flag per coin wins until taken."""

    flags: dict[str, ExitFlag] = field(default_factory=dict)

    def raise_flag(self, coin: str, reason: str, now: datetime) -> None:
        self.flags[coin] = ExitFlag(coin, reason, now)
        log.warning("exit flag", coin=coin, reason=reason)

    def take(self, coin: str) -> ExitFlag | None:
        return self.flags.pop(coin, None)

    def pending(self) -> list[ExitFlag]:
        return sorted(self.flags.values(), key=lambda f: f.ts)


# ---------- step 15: the live position manager ----------

@dataclass
class PositionManager:
    """Every tick: closed 1m candles since the last look go through the exit ladder; what it decides is sent
    (sells as limits at the bid, stops replaced new-first). The stop itself lives on the exchange: the
    ladder's own stop branch is off here, a filled exchange stop closes the position."""

    con: Any
    rules: Any                                          # ExitRules
    broker: Any                                         # Broker
    ids: Any                                            # ClientIds
    night: Callable[[], str]
    book: Callable[[str], Any]
    bars: Callable[[str, datetime, datetime], list[Any]]
    signals: Callable[[str, datetime], list[str]]
    fee_pct: Callable[[], float]
    say: Callable[[str], None]
    push: Callable[..., Any]                            # report.push.send(kind, text, usd)
    hold: Any = None                                    # HoldOver
    lot: Callable[[str], float] = lambda coin: 0.0      # noqa: E731
    live: dict[str, Any] = field(default_factory=dict)  # position id -> Pos
    seen: dict[str, datetime] = field(default_factory=dict)
    stop_ids: dict[str, str] = field(default_factory=dict)

    def load(self) -> None:
        from manage.exits import new_position  # noqa: PLC0415

        rows = self.con.execute("SELECT id, coin, entry, qty, stop, opened, stop_id, fees_usd, atr FROM positions "
                                "WHERE closed IS NULL").fetchall()
        for pid, coin, entry, qty, stop, opened, stop_id, fees, atr in rows:
            if pid not in self.live:
                t = datetime.fromisoformat(opened)
                self.live[pid] = new_position(coin, entry=entry, qty=qty, atr=atr or 0.0, opened=t,
                                              entry_fee=fees or 0.0, fee_pct=self.fee_pct(), r=self.rules,
                                              lot=self.lot(coin), stop=stop)
                self.seen[pid], self.stop_ids[pid] = t, stop_id

    async def manage(self, now: datetime) -> list[Any]:
        from core.loop import Closed  # noqa: PLC0415
        from manage.exits import clock_rules, signals, step  # noqa: PLC0415

        self.load()
        out: list[Closed] = []
        for pid, before in list(self.live.items()):
            stop_order = await self.broker.status(self.stop_ids[pid]) if self.stop_ids.get(pid) else None
            if stop_order is not None and stop_order.status == "filled":
                out += self.book_fill(pid, before, stop_order, now)
                continue
            b = self.book(before.coin)
            if b is None:                                   # no live book: no exits this tick, the stop still holds
                continue
            bid, seen, p = b.bids[0][0], self.seen[pid], before
            for bar in self.bars(p.coin, seen, now):
                p = step(p, _no_stop(bar, p), bar.ts + timedelta(minutes=1), self.rules)
                self.seen[pid] = bar.ts + timedelta(minutes=1)
            if self.hold is not None:
                p = replace(p, hold_over=p.coin in self.hold.coins)
            p = clock_rules(p, bid, now, self.rules)
            p = signals(p, self.signals(p.coin, now), bid, now, self.rules)
            got = await self.apply(pid, before, p, bid, now)
            if got is None:                                 # nothing sold: look at the same candles again next tick
                self.seen[pid] = seen
                continue
            out += got
        return out

    async def apply(self, pid: str, before: Any, p: Any, bid: float, now: datetime) -> list[Any] | None:
        """Send what the ladder decided: each exit as a limit sell at the bid (fills at what the book really
        gives, unfilled rest cancelled); stop changes new-first. None = the first sell got nothing."""
        from exec.orders import save  # noqa: PLC0415
        from manage.exits import chat  # noqa: PLC0415

        out: list[Any] = []
        done = replace(p, fills=before.fills, qty=before.qty)
        for f in p.fills[len(before.fills):]:
            cid = self.ids.new(self.night(), p.coin, f.step.replace(":", "").replace(" ", ""))
            self.ids.claim(cid)
            o = await self.broker.sell(p.coin, min(f.qty, done.qty), bid, client_id=cid)
            if not o.done:
                o = await self.broker.cancel(o.id)
            save(self.con, replace(o, ts=o.ts or now, why=f"exit {f.step}"))
            if o.filled <= 0:
                self.say(f"EXIT {p.coin} {f.step} not filled at {bid:.6g}: tries again next tick")
                if not out:
                    return None
                break
            real = replace(f, qty=o.filled, px=o.avg_px, fee_usd=o.fee_usd)
            done = replace(done, fills=(*done.fills, real), qty=max(done.qty - o.filled, 0.0))
            self.say(chat(done, real, before.stop))
            self.tell(done, real, before.stop)
            out += self.closed_rows(pid, done, real, now)
        p = done
        if not p.open:
            self.live.pop(pid, None)
            await self.cancel_stop(pid)
            return out
        self.live[pid] = p
        if p.stop != before.stop or p.qty != before.qty:
            await self.replace_stop(pid, p, now)
        return out

    async def replace_stop(self, pid: str, p: Any, now: datetime) -> None:
        """Send the new stop first, cancel the old one after it is confirmed. Never a moment without one."""
        from exec.orders import save  # noqa: PLC0415

        cid = self.ids.new(self.night(), p.coin, "s")
        self.ids.claim(cid)
        new = await self.broker.stop(p.coin, p.qty, p.stop, client_id=cid)
        save(self.con, replace(new, ts=new.ts or now))
        if new.status == "rejected":
            self.push("problem", f"{p.coin}: new stop {p.stop:.6g} rejected, old stop kept")
            return
        await self.cancel_stop(pid)
        self.stop_ids[pid] = new.id
        self.con.execute("UPDATE positions SET stop=?, stop_id=?, qty=? WHERE id=?", (p.stop, new.id, p.qty, pid))
        self.say(f"STOP {p.coin} {p.stop:.6g} id {new.id} live")

    async def cancel_stop(self, pid: str) -> None:
        sid = self.stop_ids.get(pid)
        if sid:
            await self.broker.cancel(sid)

    def book_fill(self, pid: str, p: Any, o: Any, now: datetime) -> list[Any]:
        """The exchange stop filled: the position is closed at what it really got."""
        from exec.orders import save  # noqa: PLC0415
        from manage.exits import Fill, chat  # noqa: PLC0415

        save(self.con, replace(o, ts=o.ts or now, why=o.why or "exchange stop"))
        f = Fill("trail" if p.tp2 else ("stop at entry" if p.tp1 else "stop"), o.filled, o.avg_px, o.fee_usd, now)
        p = replace(p, fills=(*p.fills, f), qty=max(p.qty - o.filled, 0.0))
        self.say(chat(p, f, p.stop))
        self.tell(p, f, p.stop)
        self.live.pop(pid, None)
        return self.closed_rows(pid, p, f, now)

    def tell(self, p: Any, f: Any, prev_stop: float) -> None:
        """Push (page 17): a profit exit as "XYZ TP1 +$x · stop → entry", a loss as "XYZ stop -$x (R)"."""
        from report.push import exit_text, loss_text  # noqa: PLC0415

        part = f.qty * (f.px - p.entry) - f.fee_usd
        if not p.open and p.pnl_usd < 0:
            self.push("loss", loss_text(p.coin, p.pnl_usd, p.r), p.pnl_usd)
            return
        total = p.pnl_usd if not p.open else part
        self.push("exit", exit_text(p.coin, f.step, total, stop_to_entry=f.step == "TP1" and p.stop != prev_stop),
                  total)

    def closed_rows(self, pid: str, p: Any, f: Any, now: datetime) -> list[Any]:
        from core import db  # noqa: PLC0415
        from core.loop import Closed  # noqa: PLC0415

        part = f.qty * (f.px - p.entry) - f.fee_usd
        if p.open:
            self.con.execute("UPDATE positions SET qty=? WHERE id=?", (p.qty, pid))
            return [Closed(p.coin, part, f.step, False)]
        self.con.execute("UPDATE positions SET qty=0, closed=?, exit_px=?, exit_why=?, pnl_usd=? WHERE id=?",
                         (db.iso(now), f.px, f.step, round(p.pnl_usd, 2), pid))
        self.con.execute("INSERT INTO journal VALUES (?,?,?,?)", (self.night(), db.iso(now), "exit_record",
                                                                  __import__("json").dumps(record_dict(p))))
        return [Closed(p.coin, part - p.entry_fee, f.step, True)]


def _no_stop(bar: Any, p: Any) -> Any:
    """Live: the exchange holds the stop; the ladder must not also sell on a stop touch."""
    return bar._replace(l=p.stop * (1 + 1e-9) + 1e-12) if bar.l <= p.stop else bar


def record_dict(p: Any) -> dict[str, Any]:
    from dataclasses import asdict  # noqa: PLC0415

    from manage.exits import record  # noqa: PLC0415
    return asdict(record(p))


def reentry_block(con: Any, coin: str, now: datetime, wait: timedelta) -> str | None:
    """Never re-enters a coin within 30 min of a stop-out."""
    row = con.execute("SELECT MAX(closed) FROM positions WHERE coin=? AND exit_why IN ('stop', 'trail', "
                      "'stop at entry')", (coin,)).fetchone()
    if row and row[0]:
        since = now - datetime.fromisoformat(row[0])
        if since < wait:
            return f"stopped out {int(since.total_seconds() // 60)} min ago: no re-entry for {wait}"
    return None
