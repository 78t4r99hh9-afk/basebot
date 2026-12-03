"""A fake 8-hour night (page 4 step 4): scripted agents, broker and outcomes on a replay clock.

Scenario (local California time, night of Mon 2026-11-30):
  23:00 window opens, TREND           23:05 one agent hangs -> timeout
  23:10 chief slow 3 loops -> shrink  01:00 scanner crashes once (exits keep running)
  03:30 laptop sleeps 10 min -> night "interrupted"   05:00-05:30 RISK-OFF   06:15 entries stop   07:00 summary
Closed trades follow a fixed script, so limits (3 losses -> pause, max 6 entries) fire on cue.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from agents.base import Agent, Ctx, Vote
from core import config, db, logs
from core.bus import Bus
from core.clock import ReplayClock, to_local
from core.loop import Closed, Components, Decision, LoopSettings, NightLoop, RegimeReading
from core.night import Calendar

LA = ZoneInfo("America/Los_Angeles")
START = datetime(2026, 11, 30, 22, 59, tzinfo=LA).astimezone(UTC)
END = datetime(2026, 12, 1, 7, 1, tzinfo=LA).astimezone(UTC)
OUTCOMES = [-50.0, -40.0, -30.0, 120.0, -20.0, 60.0]
COINS = ["AAA", "BBB", "CCC"]


def hhmm(now: datetime) -> str:
    return f"{to_local(now, 'America/Los_Angeles'):%H:%M}"


class SleepyClock(ReplayClock):
    """Replay clock whose laptop "sleeps" for 10 minutes once at 03:30."""

    slept = False

    async def sleep(self, seconds: float) -> None:
        await super().sleep(seconds)
        if not self.slept and hhmm(self.now()) == "03:30":
            self.slept = True
            await super().sleep(600)


class ScriptedAgent(Agent):
    def __init__(self, name: str, hang_at: str | None = None) -> None:
        self.name, self.hang_at, self.hung = name, hang_at, False

    def run(self, ctx: Ctx) -> Vote:
        if self.hang_at and hhmm(ctx.now) == self.hang_at and not self.hung:
            self.hung = True
            time.sleep(0.5)                                   # over the 400 ms budget
        minute = int(ctx.now.timestamp() // 600)
        score = (zlib.crc32(f"{self.name}{ctx.coin}{minute}".encode()) % 100) / 100
        return Vote(self.name, ctx.coin, "buy", score, False, (f"scripted {score:.2f}",), 1.0)


@dataclass
class FakeDesk:
    clock: ReplayClock
    opened: dict[str, datetime] = field(default_factory=dict)
    closed: int = 0
    pnl: float = 0.0
    crashed: bool = False
    slow_chief: int = 0

    def regime(self, now: datetime) -> RegimeReading:
        off = "05:00" <= hhmm(now) < "05:30"
        return RegimeReading("RISK-OFF" if off else "TREND", ("scripted",))

    def scanner(self, now: datetime) -> list[str]:
        if hhmm(now) == "01:00" and not self.crashed:
            self.crashed = True
            raise RuntimeError("scanner feed hiccup")
        return list(COINS)

    def chief(self, coin: str, votes: Sequence[Vote], regime: RegimeReading, now: datetime) -> Decision:
        if hhmm(now) == "23:10" and self.slow_chief < 9:
            self.slow_chief += 1
            time.sleep(0.6)
        low = min(votes, key=lambda v: v.score)
        if regime.state != "TREND":
            return Decision(coin, "SKIP", 0.0, 0.0, f"regime {regime.state}", tuple(votes))
        if coin in self.opened or low.score < 0.3:
            return Decision(coin, "SKIP", low.score, 0.0, f"lowest: {low.agent}", tuple(votes))
        return Decision(coin, "BUY", 0.8, 500.0, "scripted", tuple(votes))

    def enter(self, d: Decision, now: datetime) -> bool:
        self.opened[d.coin] = now
        return True

    def manage(self, now: datetime) -> list[Closed]:
        out = []
        for coin, t in list(self.opened.items()):
            if now - t >= timedelta(minutes=20):
                pnl = OUTCOMES[self.closed % len(OUTCOMES)]
                self.closed += 1
                self.pnl += pnl
                del self.opened[coin]
                out.append(Closed(coin, pnl, "scripted exit", True))
        return out


def components(desk: FakeDesk, pushes: list[tuple[str, str]]) -> Components:
    return Components(
        regime=desk.regime, scanner=desk.scanner,
        agents=(ScriptedAgent("03 whale"), ScriptedAgent("04 chart", hang_at="23:05"), ScriptedAgent("06 forecast")),
        chief=desk.chief, enter=desk.enter, manage=desk.manage, kill=lambda now: None,
        reconcile=lambda now: None, open_coins=lambda: list(desk.opened), equity=lambda: 10_000 + desk.pnl,
        is_stale=lambda coin, now: False, push=lambda kind, text: pushes.append((kind, text)),
        morning=lambda night: None, ctx_data=lambda coin, now: {})


def run(log_file: Path, db_path: Path) -> tuple[FakeDesk, list[tuple[str, str]], float]:
    """Runs the whole night. Returns the desk, the pushes and the wall seconds it took."""
    cfg = config.load()
    clock = SleepyClock(START)
    logs.setup(log_file, clock)
    con = db.connect(db_path)
    desk, pushes = FakeDesk(clock), list[tuple[str, str]]()
    loop = NightLoop(clock, Calendar.from_config(cfg), LoopSettings.from_config(cfg), components(desk, pushes),
                     con, Bus(), cfg, db_path.parent / "heartbeat.json")
    import asyncio  # noqa: PLC0415

    t0 = time.perf_counter()
    try:
        asyncio.run(loop.run(until=END))
        seconds = time.perf_counter() - t0
        logs.setup(log_file, clock)
        import structlog  # noqa: PLC0415

        structlog.get_logger(agent="test").info("fake night replayed", wall_seconds=round(seconds, 1),
                                                 pushes=len(pushes))
    finally:
        logs.setup(None)
    return desk, pushes, seconds
