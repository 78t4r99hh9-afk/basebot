"""The 24/7 loop. Each tick: snapshot -> live bars -> mark -> exits -> entries -> health.

Order of precedence, checked every tick:
  KILL file        -> the loop stops; nothing is traded
  HALT_ENTRIES     -> no new entries; exits keep running
  risk halts       -> enforced by the RiskEngine inside the trader (not here)

The loop never decides limits; it only feeds the reflex and passes its decisions
to the trader, which runs screens, a fresh quote and the risk verdict.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from basebot.clock import Clock
from basebot.config import (
    DataConfig,
    ExecutionConfig,
    Regime,
    RiskConfig,
    RunnerConfig,
    StrategyConfig,
)
from basebot.constants import ERROR_SNIPPET_CHARS, ERRORS_SHOWN, MS_PER_SECOND
from basebot.data.http import SourceError
from basebot.data.models import Window
from basebot.data.screens import screen_pool
from basebot.data.snapshot import PoolSnapshot, SnapshotIssue
from basebot.data.wiring import DataStack
from basebot.execution.trader import Outcome, PaperTrader
from basebot.reflex.bars import Bar, BarBuilder, step_seconds
from basebot.reflex.features import compute_features
from basebot.reflex.model import CalibrationArtifact
from basebot.reflex.regime import classify
from basebot.reflex.strategy import PositionState, Reflex, ReflexState
from basebot.runner.ops import Alerts, Level, Switches, write_health
from basebot.types import Action
from basebot.universe import Tradable, select_tradable

log = logging.getLogger("basebot")


def usable_price(s: PoolSnapshot | None) -> bool:
    """Good enough for bars and exits: fresh data whose only problem, if any, is that
    the fetch ran over the latency budget. Entries still require a complete snapshot
    (the trader's pool screen enforces that)."""
    if s is None or not s.price_usd:
        return False
    return set(s.issues) <= {SnapshotIssue.OVER_BUDGET}


@dataclass
class PoolLive:
    t: Tradable
    builder: BarBuilder
    row: NDArray[np.float64] | None = None
    regime: Regime = Regime.UNKNOWN

    @property
    def token(self) -> str:
        assert self.t.snapshot.token is not None
        return self.t.snapshot.token


@dataclass
class TickReport:
    ts: datetime
    killed: bool = False
    latency_ms: float = 0.0
    pools: int = 0
    complete: int = 0
    closed_bars: int = 0
    errors: list[str] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)

    @property
    def fills(self) -> int:
        return sum(o.filled for o in self.outcomes)


class Runner:
    def __init__(
        self,
        *,
        risk: RiskConfig,
        data: DataConfig,
        ex: ExecutionConfig,
        strat: StrategyConfig,
        cfg: RunnerConfig,
        stack: DataStack,
        trader: PaperTrader,
        clock: Clock,
        switches: Switches,
        alerts: Alerts,
        sleep: Callable[[float], None] = time.sleep,
        select: Callable[..., Any] = select_tradable,
    ) -> None:
        self.risk, self.data, self.ex, self.strat, self.cfg = risk, data, ex, strat, cfg
        self.stack, self.trader, self.clock = stack, trader, clock
        self.switches, self.alerts, self.sleep, self.select = switches, alerts, sleep, select
        self.step = step_seconds(strat.bars.timeframe_minutes)
        self.pools: dict[str, PoolLive] = {}
        self.last_discovery: datetime | None = None
        self.consecutive_errors = 0
        self.last_complete_at: datetime | None = None
        self.ticks = 0
        self.over_budget_ticks = 0
        self.artifact_path = Path(strat.research.artifact_path)
        self._artifact_mtime: float | None = None
        self.reflex = Reflex(strat, None)
        self.nightly_status: dict[str, Any] = {}
        self._was_halted = trader.state.drawdown_halted
        self._stop = threading.Event()

    # ---- calibration ----------------------------------------------------------------------

    def reload_artifact(self) -> bool:
        try:
            mtime = self.artifact_path.stat().st_mtime
        except FileNotFoundError:
            mtime = None
        if mtime == self._artifact_mtime:
            return False
        self._artifact_mtime = mtime
        try:
            art = CalibrationArtifact.load(self.artifact_path) if mtime is not None else None
        except (ValueError, OSError) as e:  # corrupt file: trade as if uncalibrated
            art = None
            self.alerts.raise_(
                "calibration_unreadable",
                Level.WARNING,
                f"calibration file unreadable: {str(e)[:ERROR_SNIPPET_CHARS]}",
            )
        self.reflex = Reflex(self.strat, art)
        problems = self.reflex.calibration_problems(self.clock.now())
        log.info("calibration loaded: %s", problems or "valid")
        return True

    # ---- universe ---------------------------------------------------------------------------

    def discover(self) -> None:
        now = self.clock.now()
        sel = self.select(
            self.stack,
            self.risk,
            self.data,
            self.ex,
            self.strat.research.top_pool_pages,
            self.cfg.max_pools,
        )
        keep = {t.pool: t for t in sel.tradable}
        # Pools of open positions stay watched even if they fall out of the top list.
        held_pools = {p.pool for p in self.trader.ledger.positions().values()}
        for pool in held_pools - keep.keys():
            if pool in self.pools:
                keep[pool] = self.pools[pool].t
        for pool, t in keep.items():
            if pool in self.pools:
                self.pools[pool].t = t
                continue
            b = BarBuilder(self.step)
            try:
                rows = self.stack.gecko.ohlcv(
                    pool, t.snapshot.token or "", self.strat.bars.timeframe_minutes, None
                )
                b.seed([Bar(*r) for r in rows])
            except SourceError as e:
                log.warning("warmup failed for %s: %s", t.snapshot.symbol, e)
            self.pools[pool] = PoolLive(t, b)
            self._refresh_features(self.pools[pool])
        for pool in list(self.pools):
            if pool not in keep:
                del self.pools[pool]
        self.last_discovery = now
        log.info("universe: %d pools (%d held)", len(self.pools), len(held_pools))

    def _refresh_features(self, pl: PoolLive) -> None:
        if not pl.builder.bars:
            pl.row, pl.regime = None, Regime.UNKNOWN
            return
        pl.row = compute_features(pl.builder.bars, self.strat.features)[-1]
        pl.regime = classify(pl.row, self.strat.regime)

    # ---- one tick -----------------------------------------------------------------------------

    def tick(self) -> TickReport:
        t0 = self.clock.monotonic()
        now = self.clock.now()
        rep = TickReport(now)
        if self.switches.killed():
            rep.killed = True
            return rep
        self.reload_artifact()
        due = self.last_discovery is None or now - self.last_discovery >= timedelta(
            minutes=self.cfg.rediscover_minutes
        )
        if due:
            try:
                self.discover()
            except SourceError as e:
                rep.errors.append(f"discovery: {e}")

        pools = list(self.pools)
        batch = self.stack.snapshots.build(pools) if pools else None
        snaps: dict[str, PoolSnapshot] = dict(batch.snapshots) if batch else {}
        if batch is not None:
            rep.errors += list(batch.errors)
        rep.pools = len(pools)

        closed: dict[str, Bar] = {}
        for pool, pl in self.pools.items():
            s = snaps.get(pool)
            if s is None or not usable_price(s):
                continue
            assert s.price_usd is not None
            rep.complete += int(s.complete)
            bar = pl.builder.add(int(now.timestamp()), s.price_usd, s.volume_usd.get(Window.M5))
            if bar is not None:
                closed[pool] = bar
                self._refresh_features(pl)
        rep.closed_bars = len(closed)
        if rep.complete:
            self.last_complete_at = now
        if batch is not None and not batch.within_budget:
            self.over_budget_ticks += 1

        pf = self.trader.mark(snaps)
        equity = pf.equity_usd

        # exits first, every tick, on the live price
        by_token = {pl.token: pl for pl in self.pools.values()}
        for token, pos in self.trader.ledger.positions().items():
            live = by_token.get(token)
            s = snaps.get(pos.pool)
            if live is None or s is None or not usable_price(s) or not s.price_usd:
                self.alerts.raise_(
                    f"blind:{token}",
                    Level.WARNING,
                    "open position has no fresh price; exits cannot run",
                    token=token,
                )
                continue
            bar = closed.get(pos.pool) or Bar(
                0, s.price_usd, s.price_usd, s.price_usd, s.price_usd, 0.0
            )
            st = self._position_state(
                live,
                pos.qty,
                pos.cost_usd,
                pos.opened_at,
                pf.positions_usd.get(token, 0.0),
                s.price_usd,
            )
            row = live.row if live.row is not None else np.full(1, np.nan)
            out = self.reflex.decide(
                ReflexState(token, now, row, live.regime, bar, pos.pool in closed, equity, st)
            )
            if out.decision.action is Action.SELL:
                rep.outcomes.append(self.trader.handle(out.decision, s, live.t.info))

        # entries only on bar close, only if not halted
        held = set(self.trader.ledger.positions())
        if not self.switches.entries_halted():
            for pool, bar in closed.items():
                pl = self.pools[pool]
                if pl.token in held or pl.row is None:
                    continue
                out = self.reflex.decide(
                    ReflexState(pl.token, now, pl.row, pl.regime, bar, True, equity, None)
                )
                if out.decision.action is Action.BUY:
                    rep.outcomes.append(self.trader.handle(out.decision, snaps[pool], pl.t.info))

        rep.latency_ms = (self.clock.monotonic() - t0) * MS_PER_SECOND
        self.ticks += 1
        self._after_tick(rep, snaps)
        return rep

    def _position_state(
        self, pl: PoolLive, qty: float, cost: float, opened: datetime, value: float, price: float
    ) -> PositionState:
        """Derived from the ledger and bars, so a restart loses nothing."""
        entry = cost / qty  # includes entry costs: stops and targets are conservative
        since = int(opened.timestamp())
        bars = [b for b in pl.builder.bars if b.ts > since - self.step]
        peak = max([entry, price, *(b.high for b in bars)])
        held_bars = sum(1 for b in pl.builder.bars if b.ts >= since)
        return PositionState(
            entry_price=entry, peak_price=peak, bars_held=held_bars, value_usd=value
        )

    # ---- health and alerts ------------------------------------------------------------------

    def _after_tick(self, rep: TickReport, snaps: dict[str, PoolSnapshot]) -> None:
        a = self.cfg.alerts
        self.consecutive_errors = self.consecutive_errors + 1 if rep.errors else 0
        if self.consecutive_errors >= a.consecutive_errors:
            self.alerts.raise_(
                "data_errors",
                Level.WARNING,
                f"{self.consecutive_errors} ticks in a row with data errors",
                errors=rep.errors[:ERRORS_SHOWN],
            )
        stale_after = timedelta(minutes=a.stale_data_minutes)
        stale = self.last_complete_at is None or rep.ts - self.last_complete_at > stale_after
        if stale and self.ticks > 1:
            self.alerts.raise_("stale_data", Level.WARNING, "no complete snapshot recently")
        st = self.trader.state
        if st.drawdown_halted and not self._was_halted:
            self.alerts.raise_(
                "drawdown_halt",
                Level.CRITICAL,
                "drawdown halt latched; manual reset required",
                peak=st.peak_equity_usd,
            )
        self._was_halted = st.drawdown_halted
        pf = self.trader.portfolio()
        if self.trader.engine.daily_halted(st, pf.equity_usd):
            self.alerts.raise_("daily_halt", Level.WARNING, "daily loss limit reached")
        for o in rep.outcomes:
            if o.filled and o.fill is not None:
                self.alerts.raise_(
                    f"fill:{o.fill.token}:{o.fill.ts}",
                    Level.INFO,
                    f"paper {o.fill.side} {o.fill.notional_usd:.2f} USD",
                    reason=o.fill.reason_code,
                )
        problems = self.reflex.calibration_problems(rep.ts)
        if problems:
            self.alerts.raise_(
                "calibration",
                Level.INFO,
                "calibration not valid; entries are blocked",
                problems=problems,
            )
        write_health(
            Path(self.cfg.health_file),
            {
                "ts": rep.ts.isoformat(),
                "mode": self.risk.mode,
                "ticks": self.ticks,
                "latency_ms": round(rep.latency_ms),
                "over_budget_ticks": self.over_budget_ticks,
                "pools": rep.pools,
                "complete_snapshots": rep.complete,
                "errors": rep.errors[:ERRORS_SHOWN],
                "consecutive_errors": self.consecutive_errors,
                "last_complete_at": self.last_complete_at,
                "equity_usd": pf.equity_usd,
                "open_positions": len(pf.positions_usd),
                "drawdown_halted": st.drawdown_halted,
                "daily_halted": self.trader.engine.daily_halted(st, pf.equity_usd),
                "entries_halted_switch": self.switches.entries_halted(),
                "calibration_problems": problems,
                "regimes": {pl.t.snapshot.symbol: str(pl.regime) for pl in self.pools.values()},
                "nightly": self.nightly_status,
            },
        )
        for o in rep.outcomes:
            log.info(
                "decision %s %s -> %s %s",
                o.decision.action,
                o.decision.token,
                o.stage,
                list(o.reasons)[:ERRORS_SHOWN],
            )

    # ---- run forever --------------------------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def run(
        self, max_ticks: int | None = None, after_tick: Callable[[], object] | None = None
    ) -> int:
        n = 0
        while not self._stop.is_set():
            started = self.clock.monotonic()
            try:
                rep = self.tick()
            except Exception as e:  # one bad tick must not kill a 24/7 process
                log.exception("tick failed")
                self.consecutive_errors += 1
                self.alerts.raise_("tick_exception", Level.CRITICAL, f"tick failed: {e}")
                rep = TickReport(self.clock.now(), errors=[str(e)])
            if rep.killed:
                log.warning("KILL switch present; stopping")
                return n
            if after_tick is not None:
                after_tick()
            n += 1
            if max_ticks is not None and n >= max_ticks:
                return n
            spent = self.clock.monotonic() - started
            self.sleep(max(self.cfg.tick_seconds - spent, 0.0))
        return n

    # ---- background safety refresh -------------------------------------------------------------

    def refresh_safety(self) -> list[str]:
        """Fetch missing/stale token safety reports for pools passing the pool screen.
        Slow (rate-limited) APIs; call from a worker, never from tick()."""
        now = self.clock.now()
        done: list[str] = []
        for pl in list(self.pools.values()):
            if len(done) >= self.cfg.safety_refresh_per_tick:
                break
            if not screen_pool(pl.t.snapshot, self.risk.screens, now).passed:
                continue
            rep = self.stack.safety.cached(pl.token)
            age = None if rep is None else now - rep.checked_at
            if age is not None and age < timedelta(
                minutes=self.risk.screens.max_safety_report_age_minutes
            ):
                continue
            self.stack.safety.get(pl.token, refresh=True)
            done.append(pl.token)
        return done
