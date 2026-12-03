"""The night loop (page 4). One loop, one order of steps, no surprises at 3 a.m.

Order inside a tick: 1 kill switch, 2 stops and exits, 3 reconcile, 4 new entries, 5 logs and pushes.
Exits never wait behind entries, and a crash in the entry pipeline never stops exits from running.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import structlog

from agents.base import Agent, Ctx, Vote, no_vote, safe_run
from core import db, heartbeat
from core.bus import Bus, Event
from core.clock import Clock, perf_ms
from core.config import Config
from core.limits import NightLimits
from core.night import Calendar

log = structlog.get_logger(agent="loop")
Action = Literal["BUY", "SKIP", "WATCH", "EXIT"]


@dataclass(frozen=True)
class RegimeReading:
    state: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    coin: str
    action: Action
    wscore: float
    size_usd: float
    why: str
    votes: tuple[Vote, ...] = ()


@dataclass(frozen=True)
class Closed:
    """A (partial) exit reported by position management. full=True when the position is gone."""

    coin: str
    pnl_usd: float
    reason: str
    full: bool


@dataclass
class Components:
    """Everything the loop calls. Steps 5-18 replace the idle defaults one by one."""

    regime: Callable[[datetime], RegimeReading]
    scanner: Callable[[datetime], list[str]]
    agents: Sequence[Agent]
    chief: Callable[[str, Sequence[Vote], RegimeReading, datetime], Decision]
    enter: Callable[[Decision, datetime], bool]
    manage: Callable[[datetime], list[Closed] | Awaitable[list[Closed]]]
    kill: Callable[[datetime], str | None]
    reconcile: Callable[[datetime], str | None]
    open_coins: Callable[[], list[str]]
    equity: Callable[[], float]
    is_stale: Callable[[str, datetime], bool]
    push: Callable[[str, str], None]
    morning: Callable[[str], None]
    ctx_data: Callable[[str, datetime], Mapping[str, Any]]
    on_dump: Callable[[str, str, datetime], None] = lambda coin, reason, now: None  # noqa: E731
    """Whale dump on a coin: tells position management (step 15) to exit it. Runs before exits."""
    flatten: Callable[[str, datetime], Awaitable[Any]] | None = None
    """Kill switch fired: close everything at market, cancel all orders, MODE -> PAUSED (page 12)."""
    paused: Callable[[], str | None] = lambda: None  # noqa: E731
    """Why the desk is PAUSED (kill switch), or None. Only the owner's /resume clears it."""
    judges: Sequence[tuple[Agent, float]] = ()
    """Agents that read the others' votes (08 Debate, 09 Risk), each with its own time limit in seconds."""


def idle_components(equity: float, is_stale: Callable[[str, datetime], bool]) -> Components:
    """A desk with no agents yet: Regime says RISK-OFF, Chief skips, nothing can trade."""
    def push(kind: str, text: str) -> None:
        log.warning("push", kind=kind, text=text)

    return Components(
        regime=lambda now: RegimeReading("RISK-OFF", ("regime not built yet (step 5)",)),
        scanner=lambda now: [], agents=(),
        chief=lambda coin, votes, regime, now: Decision(coin, "SKIP", 0.0, 0.0, "chief not built yet (step 13)"),
        enter=lambda d, now: False, manage=lambda now: [], kill=lambda now: None,
        reconcile=lambda now: None, open_coins=lambda: [], equity=lambda: equity, is_stale=is_stale,
        push=push, morning=lambda night: log.info("morning report not built yet (step 18)", night=night),
        ctx_data=lambda coin, now: {})


def is_dump(e: Event) -> bool:
    return e.kind == "whale" and bool(e.data.get("dump"))


@dataclass
class NightState:
    night: str
    limits: NightLimits
    equity_start: float
    loops: int = 0
    over_budget: int = 0
    shrunk: bool = False
    last_tick: datetime | None = None
    regime: RegimeReading = RegimeReading("RISK-OFF", ("no reading yet",))
    regime_at: datetime | None = None
    shortlist: list[str] = field(default_factory=list)
    scan_at: datetime | None = None
    block: str | None = None
    logged_block: str | None = None
    interrupted: bool = False
    reconcile_at: datetime | None = None
    hour: int | None = None
    slowest: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=lambda: {
        "entries": 0, "exits": 0, "pnl_usd": 0.0, "skips": 0, "timeouts": 0, "crashes": 0, "slow_loops": 0})


@dataclass
class LoopSettings:
    tick_s: float
    regime_every: timedelta
    scanner_every: timedelta
    budget_ms: float
    over_budget_streak: int
    shrink_to: int
    agent_timeout_s: float
    log_every: int
    hb_every: timedelta
    reconcile_every: timedelta
    wake_gap: timedelta

    @classmethod
    def from_config(cls, cfg: Config) -> LoopSettings:
        g = cfg.get
        return cls(tick_s=g("loop.tick_s"), regime_every=timedelta(minutes=g("loop.regime_every_min")),
                   scanner_every=timedelta(minutes=g("loop.scanner_every_min")), budget_ms=g("loop.budget_ms"),
                   over_budget_streak=g("loop.over_budget_streak"), shrink_to=g("loop.shrink_shortlist_to"),
                   agent_timeout_s=g("loop.agent_timeout_ms") / 1000, log_every=g("loop.log_every_loops"),
                   hb_every=timedelta(seconds=g("heartbeat.every_s")),
                   reconcile_every=timedelta(minutes=g("execution.reconcile_every_min")),
                   wake_gap=timedelta(seconds=g("data.stale_gap_s")))


def due(last: datetime | None, every: timedelta, now: datetime) -> bool:
    return last is None or now - last >= every


@dataclass
class NightLoop:
    clock: Clock
    cal: Calendar
    s: LoopSettings
    comps: Components
    con: sqlite3.Connection
    bus: Bus
    cfg: Config
    hb_path: Path
    st: NightState | None = None
    hb_at: datetime | None = None
    last_ms: float = 0.0

    # ----- lifecycle -----

    async def run(self, until: datetime | None = None) -> None:
        """Tick every tick_s. Inside the window: the full loop. Outside: manage open positions only."""
        while until is None or self.clock.now() < until:
            now = self.clock.now()
            if self.cal.in_window(now):
                if self.st is None:
                    self.start_night(now)
                await self.tick(now)
            else:
                if self.st is not None:
                    self.end_night(now)
                self.read_bus(now)                     # open positions still hear about dumps by day
                await self.exits(now)
            self.beat(now)
            await self.clock.sleep(self.s.tick_s)
        if self.st is not None:
            self.end_night(self.clock.now())

    def start_night(self, now: datetime) -> None:
        night = self.cal.night_id(now) or "?"
        equity = self.comps.equity()
        self.st = NightState(night, NightLimits.from_config(self.cfg, equity), equity)
        session = self.cal.session(now)
        log.info("night start", night=night, equity=equity, weekend=self.cal.weekend(now),
                 session=session.name, config_hash=self.cfg.hash)
        self.journal(now, "start", {"equity": equity, "config_hash": self.cfg.hash})

    def end_night(self, now: datetime) -> None:
        st = self.st
        assert st is not None
        self.hourly_slowest(now, force=True)
        summary = {**st.stats, "pnl_usd": round(st.stats["pnl_usd"], 2), "loops": st.loops,
                   "interrupted": st.interrupted, "shrunk": st.shrunk, "config_hash": self.cfg.hash}
        self.journal(now, "summary", summary)
        log.info("night summary", night=st.night, **summary)
        self.st = None
        self.comps.morning(st.night)

    def journal(self, now: datetime, kind: str, payload: Mapping[str, Any]) -> None:
        night = self.st.night if self.st else self.cal.night_id(now)
        self.con.execute("INSERT INTO journal VALUES (?,?,?,?)",
                         (night, db.iso(now), kind, json.dumps(payload, sort_keys=True, default=str)))

    # ----- one tick -----

    async def tick(self, now: datetime) -> None:
        st = self.st
        assert st is not None
        t0 = perf_ms()
        self.wake_check(now)
        self.read_bus(now)
        status = await self.kill_switch(now) or "ok"
        traded = bool(await self.exits(now))
        self.reconcile(now)
        decisions: list[Decision] = []
        try:
            decisions = await self.entries(now)
        except Exception as err:  # noqa: BLE001 - entries may crash; exits above already ran
            st.stats["crashes"] += 1
            status = f"crash: {type(err).__name__}: {err}"
            log.error("entry pipeline crashed", error=status)
        traded = traded or any(d.action == "BUY" for d in decisions)
        self.write(now, decisions)
        self.after_tick(now, perf_ms() - t0, status, traded)

    def wake_check(self, now: datetime) -> None:
        """Laptop slept: mark the night interrupted, throw away what was missed, rescan."""
        st = self.st
        assert st is not None
        if st.last_tick and now - st.last_tick > self.s.wake_gap:
            gap = now - st.last_tick
            st.interrupted, st.scan_at, st.regime_at = True, None, None
            events = self.bus.drain()
            self.route_dumps([e for e in events if is_dump(e)], now)   # a dump is never thrown away
            dropped = len(events)
            log.warning("desk woke after a gap: night marked interrupted", gap_s=gap.total_seconds(),
                        dropped_events=dropped)
            self.journal(now, "interrupted", {"gap_s": gap.total_seconds(), "dropped_events": dropped})
        st.last_tick = now

    def read_bus(self, now: datetime) -> None:
        events = self.bus.drain()
        for e in events:
            if e.kind in ("ws_down", "ws_up"):
                self.comps.push("problem" if e.kind == "ws_down" else "info",
                                "websocket down, REST fallback" if e.kind == "ws_down" else "websocket back")
        self.route_dumps([e for e in events if is_dump(e)], now)

    def route_dumps(self, dumps: Sequence[Event], now: datetime) -> None:
        for e in dumps:
            reason = str(e.data.get("reason", "whale dump"))
            log.warning("whale dump -> exits", coin=e.coin, reason=reason)
            self.journal(now, "whale_dump", {"coin": e.coin, "reason": reason, "seen": db.iso(e.ts)})
            self.comps.on_dump(e.coin, reason, now)

    async def kill_switch(self, now: datetime) -> str | None:
        reason = self.comps.kill(now)
        if reason and self.st and not self.st.block:
            self.st.block = f"kill switch: {reason}"
            log.error("kill switch", reason=reason)
            if self.comps.flatten is None:
                self.comps.push("problem", self.st.block)
            else:
                self.journal(now, "kill_switch", await self.comps.flatten(reason, now))
        paused = self.comps.paused()
        if paused and self.st and not self.st.block:
            self.st.block = f"PAUSED: {paused} (send /resume)"
        return f"kill: {reason}" if reason else None

    async def exits(self, now: datetime) -> list[Closed]:
        try:
            got = self.comps.manage(now)
            closed: list[Closed] = await got if inspect.isawaitable(got) else got
        except Exception as err:  # noqa: BLE001
            log.error("position management crashed", error=f"{type(err).__name__}: {err}")
            self.comps.push("problem", f"position management crashed: {err}")
            return []
        for c in closed:
            self.on_closed(c, now)
        return closed

    def on_closed(self, c: Closed, now: datetime) -> None:
        self.comps.push("exit", f"{c.coin} {c.reason} {c.pnl_usd:+.2f}")
        if self.st is None:
            return
        self.st.stats["pnl_usd"] += c.pnl_usd
        if c.full:
            self.st.stats["exits"] += 1
            msg = self.st.limits.on_close(c.pnl_usd, now)
            if msg:
                self.comps.push("limit", msg)
                log.warning("limit", text=msg)

    def reconcile(self, now: datetime) -> None:
        st = self.st
        assert st is not None
        if not due(st.reconcile_at, self.s.reconcile_every, now):
            return
        st.reconcile_at = now
        mismatch = self.comps.reconcile(now)
        if mismatch and not st.block:
            st.block = f"reconcile mismatch: {mismatch}"
            self.comps.push("problem", st.block)
            log.error("reconcile mismatch, entries stopped", detail=mismatch)

    # ----- entries -----

    async def entries(self, now: datetime) -> list[Decision]:
        st = self.st
        assert st is not None
        block = self.entry_block(now)
        if block:
            return []
        if due(st.regime_at, self.s.regime_every, now):
            st.regime, st.regime_at = self.comps.regime(now), now
        if due(st.scan_at, self.s.scanner_every, now):
            st.shortlist, st.scan_at = self.comps.scanner(now), now
        coins = st.shortlist[: self.s.shrink_to] if st.shrunk else st.shortlist
        open_coins = self.comps.open_coins()
        out = []
        for coin in coins:
            if self.comps.is_stale(coin, now):
                continue
            d = await self.decide(coin, now, open_coins)
            out.append(d)
            if d.action == "BUY" and self.comps.enter(d, now):
                st.limits.on_entry(coin)
                st.stats["entries"] += 1
                open_coins.append(coin)
                self.comps.push("entry", f"BUY {coin} ${d.size_usd:,.0f} · {d.wscore:.2f} · {d.why}")
        return out

    def entry_block(self, now: datetime) -> str | None:
        st = self.st
        assert st is not None
        if not self.cal.entries_open(now):
            block: str | None = "entries closed for the night (after cutoff)"
        else:
            block = st.block or st.limits.night_block(now, self.comps.equity())
        if block != st.logged_block:
            if block:
                log.warning("entries off", reason=block)
                if "loss limit" in block:
                    self.comps.push("limit", block)
            st.logged_block = block
        return block

    async def decide(self, coin: str, now: datetime, open_coins: list[str]) -> Decision:
        st = self.st
        assert st is not None
        block = st.limits.coin_block(coin, open_coins)
        if block:
            return Decision(coin, "SKIP", 0.0, 0.0, f"limit: {block}")
        votes = await self.run_agents(coin, now)
        return self.comps.chief(coin, votes, st.regime, now)

    async def run_agents(self, coin: str, now: datetime) -> list[Vote]:
        """Agents 03-09 in parallel. Over the time budget = "no" for this tick, logged as timeout."""
        st = self.st
        assert st is not None
        size_mult = self.cal.size_mult(now) * st.limits.size_mult
        data = {**self.comps.ctx_data(coin, now), "regime": st.regime.state, "size_mult": size_mult,
                "session_mult": self.cal.size_mult(now),
                "session": self.cal.session(now).name}
        ctx = Ctx(coin, now, data)

        async def one(agent: Agent) -> Vote:
            try:
                return await asyncio.wait_for(asyncio.to_thread(safe_run, agent, ctx), self.s.agent_timeout_s)
            except TimeoutError:
                st.stats["timeouts"] += 1
                log.warning("agent timeout", coin=coin, agent=agent.name)
                return no_vote(agent.name, coin, "timeout", self.s.agent_timeout_s * 1000)

        votes = list(await asyncio.gather(*(one(a) for a in self.comps.agents)))
        for agent, limit in self.comps.judges:                    # in order, after the others: they read votes
            jctx = Ctx(coin, now, {**data, "votes": tuple(votes), "shortlist": tuple(st.shortlist)})
            try:
                votes.append(await asyncio.wait_for(asyncio.to_thread(safe_run, agent, jctx), limit))
            except TimeoutError:
                st.stats["timeouts"] += 1
                log.warning("agent timeout", coin=coin, agent=agent.name)
                votes.append(no_vote(agent.name, coin, f"late: over {limit:g} s", limit * 1000))
        for v in votes:
            st.slowest[v.agent] = max(st.slowest.get(v.agent, 0.0), v.ms)
        return votes

    # ----- writes, logs, heartbeat -----

    def write(self, now: datetime, decisions: list[Decision]) -> None:
        st = self.st
        assert st is not None
        write_decisions(self.con, st.night, now, decisions, regime=st.regime.state, config_hash=self.cfg.hash)
        st.stats["skips"] += sum(d.action == "SKIP" for d in decisions)

    def after_tick(self, now: datetime, ms: float, status: str, traded: bool) -> None:
        st = self.st
        assert st is not None
        st.loops += 1
        slow = ms > self.s.budget_ms
        st.over_budget = st.over_budget + 1 if slow else 0
        st.stats["slow_loops"] += slow
        if st.over_budget >= self.s.over_budget_streak and not st.shrunk:
            st.shrunk = True
            log.warning("loop over budget: shortlist shrinks", loops=st.over_budget, top=self.s.shrink_to)
        if slow and status == "ok":
            status = "slow"
        if st.loops % self.s.log_every == 0 or status != "ok" or traded:
            self.loop_line(now, ms, status if not traded or status != "ok" else "trade")
        self.hourly_slowest(now)
        self.last_ms = ms

    def beat(self, now: datetime) -> None:
        """Heartbeat every N seconds, day and night: the watchdog and the dashboard read it."""
        if due(self.hb_at, self.s.hb_every, now):
            heartbeat.write(self.hb_path, now, self.last_ms, self.comps.open_coins(),
                            self.st.night if self.st else None)
            self.hb_at = now

    def loop_line(self, now: datetime, ms: float, status: str) -> None:
        st = self.st
        assert st is not None
        coins = len(st.shortlist[: self.s.shrink_to] if st.shrunk else st.shortlist)
        log.info(f"[{self.cal.local(now):%H:%M:%S}] loop #{st.loops} {ms:.0f} ms | {coins} coins | "
                 f"{len(self.comps.open_coins())} open | regime {st.regime.state} | {status}")

    def hourly_slowest(self, now: datetime, force: bool = False) -> None:
        st = self.st
        assert st is not None
        hour = self.cal.local(now).hour
        if st.hour is None:
            st.hour = hour
        if (hour != st.hour or force) and st.slowest:
            agent, ms = max(st.slowest.items(), key=lambda kv: kv[1])
            log.info("slowest agent last hour", hour=f"{st.hour:02d}:00", agent=agent, ms=round(ms, 1))
            st.slowest = {}
        st.hour = hour


def write_decisions(con: Any, night: str, now: datetime, decisions: Sequence[Decision], *, regime: str,
                    config_hash: str) -> None:
    """Every vote and every decision (page 16): the loop and the replay write the same rows."""
    ts = db.iso(now)
    con.executemany(
        "INSERT INTO votes (night, ts, coin, agent, score, veto, reasons, ms, regime, config_hash, levels) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(night, ts, v.coin, v.agent, v.score, int(v.veto), json.dumps(v.reasons), v.ms, regime, config_hash,
          json.dumps(dict(v.levels), sort_keys=True, default=str) if v.levels else None)
         for d in decisions for v in d.votes])
    con.executemany(
        "INSERT INTO decisions (night, ts, coin, action, wscore, why, size_usd, config_hash, vetoes, votes) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(night, ts, d.coin, d.action, d.wscore, d.why, d.size_usd, config_hash,
          json.dumps([v.agent for v in d.votes if v.veto]), json.dumps({v.agent: v.score for v in d.votes}))
         for d in decisions])
