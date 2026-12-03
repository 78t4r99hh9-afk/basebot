"""What the owner's Telegram commands do to the desk (page 17). Nothing here can raise a limit, a size or an
autonomy level; /flat goes through the kill switch, /pause and /skip only stop entries."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass
class DeskControl:
    con: sqlite3.Connection
    state: Any                                   # agents.risk.DeskState
    executor: Any                                # exec.Executor
    hold_over: Any                               # manage.exits.HoldOver
    exit_rules: Any                              # manage.exits.ExitRules
    fire: Callable[[str, datetime], Awaitable[dict[str, Any]]]
    equity: Callable[[], float]
    regime: Callable[[], str]
    night: Callable[[], str]
    morning: Callable[[datetime], datetime]      # when a /skip ends

    def status(self) -> str:
        night = self.night()
        pnl = self.con.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM positions WHERE night=? AND closed IS NOT "
                               "NULL", (night,)).fetchone()[0]
        open_ = self.con.execute("SELECT coin, qty, entry, stop FROM positions WHERE closed IS NULL").fetchall()
        pos = ", ".join(f"{c} {q:g} @{e:.6g} stop {s:.6g}" for c, q, e, s in open_) or "none"
        paused = self.state.paused()
        return (f"equity ${self.equity():,.2f} · night PnL {'+' if pnl >= 0 else '-'}${abs(pnl):,.2f} · regime "
                f"{self.regime()} · open: {pos}" + (f" · PAUSED ({paused})" if paused else ""))

    def why(self, coin: str) -> str:
        row = self.con.execute("SELECT ts, action, wscore, why, votes FROM decisions WHERE coin=? ORDER BY ts DESC "
                               "LIMIT 1", (coin,)).fetchone()
        if not row:
            return f"no decision on {coin} yet"
        ts, action, ws, why, votes = row
        vs = " ".join(f"{a[:2]}:{s:.2f}" for a, s in sorted(json.loads(votes or "{}").items()))
        return f"{ts[11:19]} UTC {action} {coin} {ws or 0:.2f} | {why} | votes {vs}"

    def pause(self, now: datetime) -> str:
        self.state.pause("owner /pause", now)
        return "PAUSED: no new entries; open positions are still managed. /resume to go on."

    def resume(self) -> str:
        self.state.resume()
        self.executor.resume()
        return "resumed: entries allowed again."

    async def flat(self, now: datetime) -> str:
        out = await self.fire("/flat from the owner", now)
        closed = out.get("closed", [])
        return f"FLAT: closed {', '.join(closed) or 'nothing'}; PAUSED until /resume."

    def skip(self, coin: str, now: datetime) -> str:
        until = self.morning(now)
        self.executor.skips[coin] = until
        return f"{coin} skipped until {until:%H:%M} UTC: no entries in it."

    def hold(self, coin: str) -> str:
        reply: str = self.hold_over.hold(coin, self.exit_rules)
        return reply
