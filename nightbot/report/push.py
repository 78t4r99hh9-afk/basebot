"""Pushes to the owner's own Telegram bot, and the commands the owner can send (page 17). Calm by default, loud
only when it matters.

Quiet hours (01:00-06:30 local): only entries, exits over $50, limits and problems make a sound; everything else
is silent and waits for the morning report. Max 12 pushes a night; over it they are batched into one. My choice:
a problem or a limit is never held by the cap (a desk that is down can't wait for the next batch).
The token comes from .env and is never logged, printed or put in a message. Without it a push is a log line.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any, Protocol

import structlog

from core import config, db
from core.clock import to_local
from core.config import Config

log = structlog.get_logger(agent="push")

LOUD_ALWAYS = ("problem", "limit")
LOUD_AT_NIGHT = ("entry", "problem", "limit")


@dataclass(frozen=True)
class PushRules:
    quiet_start: time
    quiet_end: time
    exit_min_usd: float
    max_night: int
    tz: str
    sure_s: float

    @classmethod
    def from_config(cls, cfg: Config) -> PushRules:
        g = cfg.get
        return cls(time.fromisoformat(g("push.quiet_start")), time.fromisoformat(g("push.quiet_end")),
                   g("push.quiet_exit_min_usd"), g("push.max_per_night"), g("desk.timezone"), g("push.flat_sure_s"))


Transport = Callable[[str, bool], Coroutine[Any, Any, bool]]          # (text, loud) -> sent?


@dataclass
class Pusher:
    """One per desk. send() decides: loud now, silent (held for the morning), or batched (over the cap)."""

    rules: PushRules
    transport: Transport | None
    now: Callable[[], datetime]
    night: Callable[[], str]
    sent: dict[str, int] = field(default_factory=dict)            # night -> pushes sent
    held: list[str] = field(default_factory=list)                 # silent: for the morning report
    batch: list[str] = field(default_factory=list)                # over the cap: one push later
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    outbox: list[tuple[str, bool]] = field(default_factory=list)  # what went out (tests, the dashboard)

    def quiet(self, at: datetime) -> bool:
        t = to_local(at, self.rules.tz).time()
        return self.rules.quiet_start <= t < self.rules.quiet_end

    def decide(self, kind: str, usd: float | None = None) -> str:
        """loud / silent / batch."""
        if kind in LOUD_ALWAYS:
            return "loud"
        if self.quiet(self.now()):
            big_exit = kind in ("exit", "loss") and usd is not None and abs(usd) > self.rules.exit_min_usd
            if kind not in LOUD_AT_NIGHT and not big_exit:
                return "silent"
        if self.sent.get(self.night(), 0) >= self.rules.max_night:
            return "batch"
        return "loud"

    def send(self, kind: str, text: str, usd: float | None = None) -> str:
        way = self.decide(kind, usd)
        log.warning("push", push=True, kind=kind, way=way, text=text)
        if way == "silent":
            self.held.append(text)
        elif way == "batch":
            self.batch.append(text)
        else:
            self.go(text, loud=True)
        return way

    def flush(self) -> int:
        """Send the batch as one push (the loop calls this every few minutes)."""
        if not self.batch:
            return 0
        items, self.batch = self.batch, []
        self.go(f"{len(items)} more:\n" + "\n".join(items), loud=False)
        return len(items)

    def go(self, text: str, *, loud: bool) -> None:
        night = self.night()
        self.sent[night] = self.sent.get(night, 0) + 1
        self.outbox.append((text, loud))
        if self.transport is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.transport(text, loud))
            return
        task = loop.create_task(self.transport(text, loud))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def morning(self) -> list[str]:
        """The silent ones, for the morning report; emptied."""
        out, self.held = self.held, []
        return out


# ---------- the message formats on the page ----------

def entry_text(coin: str, usd: float, score: float, stop_pct: float) -> str:
    return f"BUY {coin} ${usd:,.0f} · {score:.2f} · stop -{stop_pct:.1f}%"


def exit_text(coin: str, step: str, usd: float, *, stop_to_entry: bool = False) -> str:
    sign = "+" if usd >= 0 else "-"
    return f"{coin} {step} {sign}${abs(usd):,.2f}" + (" · stop → entry" if stop_to_entry else "")


def loss_text(coin: str, usd: float, r: float) -> str:
    return f"{coin} stop -${abs(usd):,.2f} ({r:+.2f} R)"


# ---------- Telegram ----------

def telegram(token: str, chat_id: str, client: Any) -> Transport:
    """sendMessage to the owner's chat. The token is only ever in the URL of this call, never in a log."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    async def send(text: str, loud: bool) -> bool:
        try:
            r = await client.post(url, json={"chat_id": chat_id, "text": text, "disable_notification": not loud})
            ok = bool(r.status_code == 200)
        except Exception as err:  # noqa: BLE001
            log.error("telegram send failed", error=type(err).__name__)     # never the url: it holds the token
            return False
        if not ok:
            log.error("telegram send refused", status=r.status_code)
        return ok

    return send


def transport_from_env(client: Any) -> Transport | None:
    if not (config.has_env("TELEGRAM_TOKEN") and config.has_env("TELEGRAM_CHAT_ID")):
        log.warning("no TELEGRAM_TOKEN / TELEGRAM_CHAT_ID in .env: pushes are log lines only")
        return None
    return telegram(config.env("TELEGRAM_TOKEN"), config.env("TELEGRAM_CHAT_ID"), client)


# ---------- the module-level push the desk calls ----------

_pusher: Pusher | None = None


def install(p: Pusher | None) -> None:
    global _pusher  # noqa: PLW0603
    _pusher = p


def send(kind: str, text: str, usd: float | None = None) -> None:
    """Send one push through the installed Pusher; before one is installed, a log line."""
    if _pusher is None:
        log.warning("push", push=True, kind=kind, text=text)
        return
    _pusher.send(kind, text, usd)


# ---------- commands ----------

class Desk(Protocol):
    def status(self) -> str: ...
    def why(self, coin: str) -> str: ...
    def pause(self, now: datetime) -> str: ...
    def resume(self) -> str: ...
    def flat(self, now: datetime) -> Awaitable[str]: ...
    def skip(self, coin: str, now: datetime) -> str: ...
    def hold(self, coin: str) -> str: ...


@dataclass
class Commands:
    """/status /why XYZ /pause /resume /flat (asks "sure?" first) /skip XYZ /hold XYZ. Only the owner's chat id is
    accepted; anyone else is ignored and logged. Every command and what it changed goes in the journal."""

    owner_chat: str
    desk: Desk
    con: sqlite3.Connection | None
    night: Callable[[], str]
    sure_s: float
    flat_asked: datetime | None = None

    async def handle(self, chat_id: str, text: str, now: datetime) -> str | None:
        if str(chat_id) != str(self.owner_chat):
            log.warning("telegram command from a strange chat id: ignored", chat_id=str(chat_id)[:20])
            return None
        parts = text.strip().split()
        cmd = parts[0].lower().split("@")[0] if parts else ""
        arg = parts[1].upper() if len(parts) > 1 else ""
        reply = await self.run(cmd, arg, now)
        self.journal(now, text, reply)
        return reply

    async def run(self, cmd: str, arg: str, now: datetime) -> str:
        d = self.desk
        if cmd == "/status":
            return d.status()
        if cmd == "/why" and arg:
            return d.why(arg)
        if cmd == "/pause":
            return d.pause(now)
        if cmd == "/resume":
            return d.resume()
        if cmd == "/flat":
            if arg == "SURE" and self.flat_asked and now - self.flat_asked <= timedelta(seconds=self.sure_s):
                self.flat_asked = None
                return await d.flat(now)
            self.flat_asked = now
            return f"Sure? This closes every desk position at market. Send /flat sure within {self.sure_s:g} s."
        if cmd == "/skip" and arg:
            return d.skip(arg, now)
        if cmd == "/hold" and arg:
            return d.hold(arg)
        return "commands: /status /why XYZ /pause /resume /flat /skip XYZ /hold XYZ"

    def journal(self, now: datetime, text: str, reply: str) -> None:
        if self.con is not None:
            self.con.execute("INSERT INTO journal VALUES (?,?,?,?)", (self.night(), db.iso(now), "command",
                                                                       json.dumps({"sent": text, "did": reply})))


async def poll(token: str, client: Any, commands: Commands, now: Callable[[], datetime],
               send_reply: Callable[[str], Awaitable[bool]]) -> None:
    """Long-poll getUpdates; answer the owner, ignore everyone else."""
    url, offset = f"https://api.telegram.org/bot{token}/getUpdates", 0
    while True:
        try:
            r = await client.get(url, params={"timeout": 30, "offset": offset}, timeout=40)
            for u in r.json().get("result", []):
                offset = u["update_id"] + 1
                msg = u.get("message") or {}
                reply = await commands.handle(str((msg.get("chat") or {}).get("id")), msg.get("text") or "", now())
                if reply:
                    await send_reply(reply)
        except Exception as err:  # noqa: BLE001
            log.warning("telegram poll failed", error=type(err).__name__)
            await asyncio.sleep(5)
