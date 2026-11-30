"""Portfolio backtest for the regime agent: one account, all tokens on one 15-minute clock,
emergency brake before every entry, costs on every fill. No future data: at bar i the
simulator decides with tags[i] (built from bars < i) and fills at bars[i].open.

Conservative fill rules:
  - stop inside a bar: fill at the stop, or at the open if the bar opened below it
  - if a bar touches both the stop and the target, the stop wins
  - positions still open at the end of a window are sold at the last open (with costs)
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import fmean

from basebot.constants import BPS_PER_UNIT, HOURS_PER_DAY, SECONDS_PER_HOUR, V2_RESERVE_SIDES
from basebot.reflex.bars import Bar
from basebot.regimes.brake import BrakeConfig, BrakeState, check_entry
from basebot.regimes.strategies import Params, Plan, calm, nervous, ranging
from basebot.regimes.tagger import LiquiditySample, Regime, Tag

DAY_SECONDS = HOURS_PER_DAY * SECONDS_PER_HOUR
STRATEGIES: dict[Regime, Callable[[list[Bar], list[Tag], int, Params], Plan | None]] = {
    Regime.CALM: calm.plan,
    Regime.RANGING: ranging.plan,
    Regime.NERVOUS: nervous.plan,
}


@dataclass(frozen=True)
class Costs:
    haircut_bps: float  # MEV + latency safety margin per side (config/execution.yaml)
    gas_usd: float  # per swap
    mult: float = 1.0  # 2.0 = stress test: fees, impact and haircuts doubled

    def side_pct(self, fee_bps: float, size_usd: float, liq_usd: float) -> float:
        impact_bps = (
            size_usd / (liq_usd / V2_RESERVE_SIDES) * BPS_PER_UNIT if liq_usd > 0 else math.inf
        )
        var = (fee_bps + impact_bps + self.haircut_bps) * self.mult
        return var / 100 + self.gas_usd / size_usd * 100


@dataclass
class TokenData:
    symbol: str
    bars: list[Bar]
    tags: list[Tag]
    fee_bps: float
    liq_now_usd: float
    depth: list[LiquiditySample]
    passes_filter: bool
    idx: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.idx = {b.ts: i for i, b in enumerate(self.bars)}
        self._cum = [0.0]
        for b in self.bars:
            self._cum.append(self._cum[-1] + b.close)
        self._dts = [s.ts for s in self.depth]
        now_px = self.bars[-1].close if self.bars else 0.0
        self._now = self.depth[-1].depth * math.sqrt(now_px) if self.depth and now_px else 0.0

    def avg_close(self, end: int, n: int) -> float:
        """Average close of bars[end - n : end] (bars before index `end`)."""
        lo = max(0, end - n)
        return (self._cum[end] - self._cum[lo]) / (end - lo) if end > lo else math.nan

    def liq_usd(self, ts: int, px: float) -> float:
        """Pool liquidity in USD at time ts (estimate): today's USD liquidity scaled by the
        on-chain depth * sqrt(price) then vs now (value of a price-neutral depth)."""
        j = bisect.bisect_left(self._dts, ts) - 1
        if j < 0 or not self._now:
            return 0.0
        return self.liq_now_usd * self.depth[j].depth * math.sqrt(px) / self._now


@dataclass
class Position:
    sym: str
    plan: Plan
    regime: Regime
    entry_ts: int
    entry_px: float
    size_usd: float
    entry_cost_usd: float
    stop: float
    high_close: float
    bars_held: int = 0
    exit_next_open: str | None = None


@dataclass(frozen=True)
class Trade:
    sym: str
    strategy: str
    regime: str
    entry_ts: int
    exit_ts: int
    entry_px: float
    exit_px: float
    size_usd: float
    cost_usd: float
    pnl_usd: float  # after all costs
    why_in: str
    why_out: str


@dataclass
class Result:
    trades: list[Trade]
    curve: list[tuple[int, float]]
    alerts: list[str]
    blocked: dict[str, int]
    start_equity: float
    end_equity: float
    peak_equity: float

    @property
    def net_pct(self) -> float:
        return (self.end_equity / self.start_equity - 1) * 100

    @property
    def max_dd_pct(self) -> float:
        peak, dd = self.start_equity, 0.0
        for _, e in self.curve:
            peak = max(peak, e)
            dd = max(dd, (1 - e / peak) * 100)
        return dd


def simulate(
    data: Sequence[TokenData],
    params: Params,
    costs: Costs,
    cfg: BrakeConfig,
    start_ts: int,
    end_ts: int,
    equity: float,
    enabled: frozenset[str] = frozenset({"CALM", "RANGING", "NERVOUS"}),
    planner: Callable[[TokenData, int], Plan | None] | None = None,
) -> Result:
    """`planner` (experiments only) replaces the per-regime strategies for every bar."""
    step = data[0].bars[1].ts - data[0].bars[0].ts
    cash = equity
    st = BrakeState(peak_equity=equity)
    pos: dict[str, Position] = {}
    trades: list[Trade] = []
    curve: list[tuple[int, float]] = []
    alerts: list[str] = []
    blocked: dict[str, int] = {}
    nervous_last: dict[str, int] = {}
    nervous_day: dict[str, int] = {}
    last_px: dict[str, float] = {}

    def close(p: Position, ts: int, px: float, why: str) -> None:
        nonlocal cash
        t = by_sym[p.sym]
        gross = p.size_usd * px / p.entry_px
        exit_cost = gross * costs.side_pct(t.fee_bps, gross, t.liq_usd(ts, px)) / 100
        cash += gross - exit_cost
        cost = p.entry_cost_usd + exit_cost
        trades.append(
            Trade(
                p.sym,
                p.plan.strategy,
                p.regime.value,
                p.entry_ts,
                ts,
                p.entry_px,
                px,
                p.size_usd,
                cost,
                gross - exit_cost - p.size_usd - p.entry_cost_usd,
                p.plan.reason,
                why,
            )
        )
        st.order_times.append(ts)
        del pos[p.sym]

    by_sym = {t.symbol: t for t in data}
    grid = range(start_ts - start_ts % step, end_ts, step)
    for ts in grid:
        live = [(t, t.idx[ts]) for t in data if ts in t.idx]
        # 1. exits decided at the open (time stop, regime, target hit at last close)
        for t, i in live:
            p = pos.get(t.symbol)
            if p is None:
                continue
            p.bars_held += 1
            o = t.bars[i].open
            if p.exit_next_open:
                close(p, ts, o, p.exit_next_open)
            elif p.plan.exit_on_free_fall and t.tags[i].regime is Regime.FREE_FALL:
                close(p, ts, o, "regime turned FREE_FALL")
            elif p.bars_held > p.plan.max_hold_bars:
                close(p, ts, o, f"time stop ({p.plan.max_hold_bars} bars)")
        # 2. mark to market at the open, update the brake
        for t, i in live:
            last_px[t.symbol] = t.bars[i].open
        eq = cash + sum(p.size_usd * last_px[s] / p.entry_px for s, p in pos.items())
        alerts += [f"{_t(ts)} {a}" for a in st.on_mark(ts, eq, cfg)]
        # 3. entries
        for t, i in live:
            if t.symbol in pos or i <= 1:
                continue
            reg = t.tags[i].regime
            if planner is not None:
                plan = planner(t, i)
                if plan is None or plan.strategy not in enabled:
                    continue
            else:
                fn = STRATEGIES.get(reg)
                if fn is None or reg.value not in enabled:
                    continue
                plan = fn(t.bars, t.tags, i, params)
            if plan is None:
                continue
            o = t.bars[i].open
            if plan.stop >= o:
                continue  # price already below the stop: no trade
            if plan.strategy == "NERVOUS":
                if (
                    ts - nervous_last.get(t.symbol, start_ts - end_ts)
                    < params.nervous_gap_bars * step
                ):
                    continue
                if nervous_day.get(st.day, 0) >= params.nervous_entries_per_day:
                    continue
            stop_frac = (o - plan.stop) / o
            size = eq * cfg.risk_per_trade_pct / 100 * plan.risk_mult / stop_frac
            exposure = sum(p.size_usd for p in pos.values())
            liq = t.liq_usd(ts, o)
            size = min(
                size,
                eq * cfg.max_position_pct / 100,
                eq * cfg.max_exposure_pct / 100 - exposure,
                liq * cfg.max_pool_share_pct / 100,
                cash,
            )
            if size <= 0:
                blocked["no room (exposure / cash / pool size)"] = (
                    blocked.get("no room (exposure / cash / pool size)", 0) + 1
                )
                continue
            cost_pct = costs.side_pct(t.fee_bps, size, liq)
            fails = check_entry(
                st,
                cfg,
                ts,
                len(pos),
                plan.stop > 0,
                _empty_run(t.bars, i),
                t.passes_filter,
                cost_pct,
            )
            if fails:
                for f in fails:
                    key = f.split(":")[0].split(" (")[0]
                    blocked[key] = blocked.get(key, 0) + 1
                continue
            cost = size * cost_pct / 100
            cash -= size + cost
            pos[t.symbol] = Position(t.symbol, plan, reg, ts, o, size, cost, plan.stop, o)
            st.order_times.append(ts)
            if plan.strategy == "NERVOUS":
                nervous_last[t.symbol] = ts
                nervous_day[st.day] = nervous_day.get(st.day, 0) + 1
        # 4. inside the bar: stops; at the close: trailing and targets
        for t, i in live:
            p = pos.get(t.symbol)
            if p is None:
                continue
            b = t.bars[i]
            if b.low <= p.stop:
                close(p, ts, min(b.open, p.stop), "stop hit")
                continue
            p.high_close = max(p.high_close, b.close)
            pl = p.plan
            if (
                pl.trail_atr
                and pl.trail_arm_atr
                and p.high_close >= p.entry_px + pl.trail_arm_atr * pl.atr
            ):
                p.stop = max(p.stop, p.high_close - pl.trail_atr * pl.atr)
            if pl.target is not None and b.close >= pl.target:
                p.exit_next_open = "range middle reached"
            if pl.exit_below_avg_bars and b.close < t.avg_close(i + 1, pl.exit_below_avg_bars):
                p.exit_next_open = "closed below its average"
            if pl.exit_daily_below_avg_days and (b.ts + step) % DAY_SECONDS == 0:
                per_day = DAY_SECONDS // step  # this bar is the last of its UTC day
                closes = [
                    t.bars[i - k * per_day].close
                    for k in range(pl.exit_daily_below_avg_days)
                    if i - k * per_day >= 0
                ]
                if len(closes) == pl.exit_daily_below_avg_days and b.close < fmean(closes):
                    p.exit_next_open = "daily close below its average"
        for t, i in live:
            last_px[t.symbol] = t.bars[i].close
        curve.append((ts, cash + sum(p.size_usd * last_px[s] / p.entry_px for s, p in pos.items())))
    for s, p in list(pos.items()):
        close(p, grid[-1] if len(grid) else start_ts, last_px[s], "end of test window")
    end = cash
    return Result(trades, curve, alerts, blocked, equity, end, st.peak_equity)


def _empty_run(bars: list[Bar], i: int) -> int:
    """How many bars in a row before bar i had no trades (price carried forward). This is
    how old the last real price is, in bars."""
    n = 0
    while i - 1 - n >= 0 and bars[i - 1 - n].volume_usd == 0:
        n += 1
    return n


def buy_and_hold(
    data: Sequence[TokenData], costs: Costs, start_ts: int, end_ts: int, equity: float
) -> float:
    """Equal weight in every filtered token that has bars in the window; buy at the first
    open, sell at the last close; both sides pay costs. Returns end equity."""
    legs = []
    for t in data:
        if not t.passes_filter:
            continue
        # same rule as the agent: no trade before the pool's liquidity is known
        inside = [b for b in t.bars if start_ts <= b.ts < end_ts and t.liq_usd(b.ts, b.open) > 0]
        if inside:
            legs.append((t, inside[0], inside[-1]))
    if not legs:
        return equity
    per = equity / len(legs)
    out = 0.0
    for t, first, last in legs:
        c_in = costs.side_pct(t.fee_bps, per, t.liq_usd(first.ts, first.open)) / 100
        units = per * (1 - c_in) / first.open
        gross = units * last.close
        c_out = costs.side_pct(t.fee_bps, gross, t.liq_usd(last.ts, last.close)) / 100
        out += gross * (1 - c_out)
    return out


def _t(ts: int) -> str:
    from datetime import datetime

    from basebot.regimes.brake import PACIFIC

    return datetime.fromtimestamp(ts, PACIFIC).strftime("%Y-%m-%d %H:%M PT")
