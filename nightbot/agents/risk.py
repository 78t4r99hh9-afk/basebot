"""Agent 09 Risk Manager and the kill switch (page 12).

It doesn't care how good the setup looks. It decides how much, or whether at all. It has a veto and uses it.

  risk_usd  = equity * risk_pct * regime_mult * streak_mult * session_mult
  stop_dist = stop_atr_15m * ATR_15m
  qty       = risk_usd / (stop_dist + costs per coin)      fees + expected slippage are part of the risk
  cap       qty * price <= equity * max_position_pct, and never the 20% cash reserve
Correlated coins (30-day 1h returns over risk.corr_max) share one slot and one position's risk.
All open risk max 2% of equity.
Never raises its own limits, never moves a stop further away, never adds to a loser, never uses leverage.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import structlog

from agents.base import Agent, Ctx, Vote
from agents.chart import Bar, closed
from core import db
from core.config import Config
from core.indicators import atr

log = structlog.get_logger(agent="09 Risk")


@dataclass(frozen=True)
class RiskRules:
    risk_pct: float
    stop_atr: float
    max_pos_pct: float
    regime_mult: Mapping[str, float]
    loss_n: int
    loss_mult: float
    win_n: int
    win_mult: float
    corr_days: int
    corr_max: float
    max_open_risk: float
    min_stop: float
    max_stop: float
    max_cost_share: float
    api_veto_n: int
    api_veto_window: timedelta
    balance_pct: float
    kill_drop: float
    kill_api_n: int
    kill_api_window: timedelta
    kill_close_s: float
    week_loss: float
    week_mult: float
    reserve_pct: float
    max_open: int
    night_loss: float
    atr_n: int

    @classmethod
    def from_config(cls, cfg: Config) -> RiskRules:
        g = cfg.get
        return cls(risk_pct=g("risk.risk_pct"), stop_atr=g("risk.stop_atr_15m"), max_pos_pct=g("risk.max_position_pct"),
                   regime_mult={k.replace("_", "-"): v for k, v in g("risk.regime_mult").items()},
                   loss_n=g("risk.streak_loss_count"), loss_mult=g("risk.streak_loss_mult"),
                   win_n=g("risk.streak_win_count"), win_mult=g("risk.streak_win_mult"),
                   corr_days=g("risk.corr_days"), corr_max=g("risk.corr_max"),
                   max_open_risk=g("risk.max_open_risk_pct"), min_stop=g("risk.min_stop_pct"),
                   max_stop=g("risk.max_stop_pct"), max_cost_share=g("risk.max_cost_share_of_stop_pct"),
                   api_veto_n=g("risk.api_errors_veto"),
                   api_veto_window=timedelta(minutes=g("risk.api_errors_veto_window_min")),
                   balance_pct=g("risk.balance_mismatch_pct"), kill_drop=g("risk.kill_equity_drop_pct"),
                   kill_api_n=g("risk.kill_api_errors"),
                   kill_api_window=timedelta(minutes=g("risk.kill_api_errors_window_min")),
                   kill_close_s=g("risk.kill_close_max_s"), week_loss=g("risk.week_loss_pct"),
                   week_mult=g("risk.week_loss_size_mult"), reserve_pct=g("risk.reserve_pct"),
                   max_open=g("limits.max_open"), night_loss=g("limits.night_loss_pct"), atr_n=g("chart.atr_period"))


# ---------- the account (desk positions only: coins the owner holds are never counted or touched) ----------

@dataclass(frozen=True)
class OpenPos:
    coin: str
    qty: float
    entry: float
    stop: float                                  # on the exchange; a position without one must not exist
    costs_usd: float = 0.0                       # fees + expected slippage still to pay on the way out

    @property
    def risk_usd(self) -> float:
        return max(self.entry - self.stop, 0.0) * self.qty + self.costs_usd


@dataclass(frozen=True)
class Account:
    """What the Risk Manager reads. equity = quote cash + desk positions at the last price."""

    cash_usd: float
    positions: tuple[OpenPos, ...] = ()
    prices: Mapping[str, float] = field(default_factory=dict)
    equity_night_start: float = 0.0
    results: tuple[float, ...] = ()              # closed desk trades' PnL, oldest first (streak)
    week_cut: bool = False                       # week loss over 6%: x0.5 until a new week and the owner says ok
    night_loss_hit: bool = False
    exchange_ok: str | None = None               # None = normal, else why not
    api_errors: int = 0                          # in the last api_veto_window
    balance_exchange: float | None = None        # None = no keys (DRY): check off
    balance_db: float | None = None

    @property
    def equity(self) -> float:
        return self.cash_usd + sum(p.qty * self.prices.get(p.coin, p.entry) for p in self.positions)

    @property
    def open_risk_usd(self) -> float:
        return sum(p.risk_usd for p in self.positions)


def streak_mult(results: Sequence[float], r: RiskRules) -> float:
    """After N losses in a row x0.5; back to x1.0 after M wins in a row. Never above 1."""
    mult, losses, wins = 1.0, 0, 0
    for pnl in results:
        if pnl < 0:
            losses, wins = losses + 1, 0
            if losses >= r.loss_n:
                mult = r.loss_mult
        else:
            losses, wins = 0, wins + 1
            if wins >= r.win_n:
                mult = r.win_mult
    return min(mult, 1.0)


def losses_in_a_row(results: Sequence[float]) -> int:
    n = 0
    for pnl in reversed(results):
        if pnl >= 0:
            break
        n += 1
    return n


# ---------- correlation ----------

def returns_1h(con: sqlite3.Connection, coin: str, now: datetime, days: int) -> dict[datetime, float]:
    rows = con.execute("SELECT ts, c FROM candles WHERE coin=? AND tf='1h' AND ts>=? AND ts<? ORDER BY ts",
                       (coin, db.iso(now - timedelta(days=days, hours=1)), db.iso(now))).fetchall()
    out, prev = {}, None
    for ts, c in rows:
        if prev:
            out[datetime.fromisoformat(ts)] = c / prev - 1
        prev = c
    return out


def correlation(a: Mapping[datetime, float], b: Mapping[datetime, float]) -> float | None:
    """Pearson on the hours both have. Under a day of overlap: unknown."""
    common = sorted(set(a) & set(b))
    if len(common) < 24:
        return None
    x, y = np.array([a[t] for t in common]), np.array([b[t] for t in common])
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


# ---------- the size ----------

@dataclass(frozen=True)
class Sizing:
    ok: bool
    qty: float
    size_usd: float
    risk_usd: float                 # stop distance + costs, what is actually at risk
    stop: float
    stop_pct: float
    cost_pct: float                 # fees + slippage, round trip, % of price
    vetoes: tuple[str, ...]
    formula: str                    # the full sum with numbers, so the owner can redo it by hand
    resized: str = ""
    group: tuple[str, ...] = ()     # open coins it counts as one position with


def size(coin: str, price: float, atr15: float, acct: Account, *, regime: str, session_mult: float,
         fee_pct: float, slip_pct: float, corr: Mapping[str, float | None], r: RiskRules) -> Sizing:
    eq = acct.equity
    regime_m = r.regime_mult.get(regime, 0.0)
    streak_m = streak_mult(acct.results, r)
    week_m = r.week_mult if acct.week_cut else 1.0
    target = eq * r.risk_pct / 100 * regime_m * streak_m * session_mult * week_m
    stop_dist = r.stop_atr * atr15
    stop = price - stop_dist
    stop_pct = stop_dist / price * 100 if price > 0 else math.inf
    cost_pct = 2 * fee_pct + 2 * slip_pct                       # in and out
    cost_per_coin = price * cost_pct / 100
    qty = target / (stop_dist + cost_per_coin) if stop_dist + cost_per_coin > 0 else 0.0
    steps = [f"risk_usd = {eq:,.2f} x {r.risk_pct:g}% x regime {regime_m:g} x streak {streak_m:g} x session "
             f"{session_mult:g}" + (f" x week {week_m:g}" if acct.week_cut else "") + f" = {target:,.2f}"]
    steps.append(f"stop_dist = {r.stop_atr:g} x ATR15m {atr15:.6g} = {stop_dist:.6g} ({stop_pct:.2f}%), "
                 f"stop {stop:.6g}")
    steps.append(f"qty = {target:,.2f} / ({stop_dist:.6g} + costs {cost_per_coin:.6g}) = {qty:.6g}")
    vetoes = list(vetoes_for(acct, stop_pct, cost_pct, r))
    resized = ""
    # caps, each can only shrink the size
    cap_pos = eq * r.max_pos_pct / 100 / price if price > 0 else 0.0
    reserve_room = max(acct.cash_usd - eq * r.reserve_pct / 100, 0.0) / price if price > 0 else 0.0
    if qty > cap_pos:
        qty, resized = cap_pos, f"cap {r.max_pos_pct:g}% of equity"
    if qty > reserve_room:
        qty, resized = reserve_room, f"keeps the {r.reserve_pct:g}% cash reserve"
    group = tuple(c for c, x in corr.items() if x is not None and x > r.corr_max)
    open_coins = {p.coin for p in acct.positions}
    slots = len(open_coins) if group else len(open_coins) + 1
    if coin in open_coins:
        vetoes.append(f"already holding {coin}: never adds to a position")
    if slots > r.max_open or (not group and len(open_coins) >= r.max_open):
        vetoes.append(f"{len(open_coins)} open positions already (max {r.max_open})")
    per_unit = stop_dist + cost_per_coin
    room = eq * r.max_open_risk / 100 - acct.open_risk_usd
    if group:                                                   # correlated: shares one position's risk
        used = sum(p.risk_usd for p in acct.positions if p.coin in group)
        room = min(room, eq * r.risk_pct / 100 - used)
    if qty * per_unit > room:
        before = qty * per_unit / eq * 100 if eq else 0.0
        qty = max(room, 0.0) / per_unit if per_unit > 0 else 0.0
        why = f"correlated with {', '.join(group)}: counts as 1 position" if group else \
            f"open risk {acct.open_risk_usd / eq * 100:.1f}% -> {acct.open_risk_usd / eq * 100 + before:.1f}%? NO"
        resized = f"{why} -> resize to ${qty * price:,.0f}, risk {qty * per_unit / eq * 100:.2f}%"
    if qty <= 0 and not vetoes:
        vetoes.append("no risk room left" if target > 0 else f"size x0 ({regime})")
    risk_usd = qty * per_unit
    steps.append(f"size = {qty:.6g} x {price:.6g} = ${qty * price:,.2f}; risk = ${risk_usd:,.2f} "
                 f"({risk_usd / eq * 100 if eq else 0:.2f}%)" + (f"; {resized}" if resized else ""))
    return Sizing(not vetoes, qty, qty * price, risk_usd, stop, stop_pct, cost_pct, tuple(vetoes), " | ".join(steps),
                  resized, group)


def vetoes_for(acct: Account, stop_pct: float, cost_pct: float, r: RiskRules) -> list[str]:
    out = []
    if acct.night_loss_hit:
        out.append(f"night loss limit {r.night_loss:g}% hit")
    if stop_pct < r.min_stop:
        out.append(f"stop {stop_pct:.2f}% under {r.min_stop:g}%: too tight, noise")
    if stop_pct > r.max_stop:
        out.append(f"stop {stop_pct:.2f}% over {r.max_stop:g}%: too wide")
    if stop_pct > 0 and cost_pct / stop_pct * 100 > r.max_cost_share:
        out.append(f"fees + slippage {cost_pct:.2f}% = {cost_pct / stop_pct * 100:.0f}% of the stop "
                   f"(max {r.max_cost_share:g}%)")
    if acct.exchange_ok:
        out.append(f"exchange not normal: {acct.exchange_ok}")
    if acct.api_errors > r.api_veto_n:
        out.append(f"{acct.api_errors} API errors in {r.api_veto_window.total_seconds() / 60:.0f} min")
    if acct.balance_exchange is not None and acct.balance_db:
        diff = abs(acct.balance_exchange / acct.balance_db - 1) * 100
        if diff > r.balance_pct:
            out.append(f"exchange balance differs from the db by {diff:.1f}%")
    return out


def risk_table(acct: Account, r: RiskRules) -> list[dict[str, Any]]:
    """The dashboard's risk table: item, now, limit."""
    eq = acct.equity
    pnl = (eq / acct.equity_night_start - 1) * 100 if acct.equity_night_start else 0.0
    return [{"item": "risk per trade", "now": f"{r.risk_pct:g}%", "limit": f"{r.risk_pct:g}%"},
            {"item": "open risk", "now": f"{acct.open_risk_usd / eq * 100 if eq else 0:.1f}%",
             "limit": f"{r.max_open_risk:g}%"},
            {"item": "night PnL", "now": f"{pnl:+.1f}%", "limit": f"-{r.night_loss:g}%"},
            {"item": "open positions", "now": len(acct.positions), "limit": r.max_open},
            {"item": "losses in a row", "now": losses_in_a_row(acct.results), "limit": r.loss_n}]


@dataclass
class RiskManager(Agent):
    """Reads ctx.data: "account" (Account), "bars" (15m), "price", "regime", "session_mult", "fee_pct",
    "votes" (05 Flow's slippage at the planned size) and "corr" ({open coin: 30-day 1h correlation})."""

    rules: RiskRules
    name: str = "09 Risk"

    def run(self, ctx: Ctx) -> Vote:
        d, r = ctx.data, self.rules
        acct: Account | None = d.get("account")
        bars15 = closed((d.get("bars") or {}).get("15m", ()), "15m", ctx.now)
        price = d.get("price") or (bars15[-1].c if bars15 else None)
        if acct is None or not price or len(bars15) <= r.atr_n:
            return Vote(self.name, ctx.coin, "none", 0.0, True, ("no account, price or 15m candles: no trade",), 0.0)
        a15 = atr15(bars15, r)
        flow = next((v for v in d.get("votes", ()) if v.agent.startswith("05")), None)
        slip = (flow.levels or {}).get("slip_est_pct") if flow else None
        style = d.get("order_style", "maker")
        slip_pct = 0.0 if style == "maker" else (slip if slip is not None else 0.0)
        s = size(ctx.coin, price, a15, acct, regime=str(d.get("regime", "RISK-OFF")),
                 session_mult=float(d.get("session_mult", 1.0)), fee_pct=float(d.get("fee_pct") or 0.0),
                 slip_pct=slip_pct, corr=d.get("corr", {}), r=r)
        eq = acct.equity
        head = (f"{'OK' if s.ok else 'VETO'} size ${s.size_usd:,.0f} risk ${s.risk_usd:,.0f} "
                f"({s.risk_usd / eq * 100 if eq else 0:.2f}%), stop -{s.stop_pct:.1f}%")
        reasons = (head, *s.vetoes, *([s.resized] if s.resized else []))
        log.info(f"09 Risk {ctx.coin} {head}" + (f" -> {s.resized}" if s.resized else ""), formula=s.formula,
                 vetoes=list(s.vetoes))
        levels = {"qty": s.qty, "size_usd": round(s.size_usd, 2), "risk_usd": round(s.risk_usd, 2),
                  "stop": s.stop, "stop_pct": round(s.stop_pct, 3), "cost_pct": round(s.cost_pct, 3),
                  "formula": s.formula, "group": list(s.group), "table": risk_table(acct, r)}
        return Vote(self.name, ctx.coin, "buy" if s.ok else "none", 1.0 if s.ok else 0.0, not s.ok, reasons, 0.0,
                    levels=levels)


def atr15(bars: Sequence[Bar], r: RiskRules) -> float:
    return atr([b.h for b in bars], [b.l for b in bars], [b.c for b in bars], r.atr_n)[-1]


# ---------- kill switch ----------

class Flattener(Protocol):
    """What the kill switch needs from the broker (step 14): spot only, no withdrawals, ever."""

    async def cancel_all(self) -> int: ...
    async def close_all_market(self) -> list[str]: ...


@dataclass
class ApiErrors:
    """Exchange API errors seen, for the kill switch (5 in 1 min) and the veto (over 3 in 5 min)."""

    seen: deque[datetime] = field(default_factory=deque)

    def record(self, now: datetime) -> None:
        self.seen.append(now)

    def count(self, now: datetime, window: timedelta) -> int:
        while self.seen and now - self.seen[0] > timedelta(minutes=10):
            self.seen.popleft()
        return sum(1 for t in self.seen if now - t <= window)


@dataclass
class DeskState:
    """data/desk_state.json: PAUSED (kill switch) and the weekly size cut. The kill switch is the only thing
    that writes PAUSED; only the owner clears it (/resume). It never touches .env and never sets LIVE."""

    path: Path

    def read(self) -> dict[str, Any]:
        try:
            return dict(json.loads(self.path.read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def write(self, state: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, sort_keys=True))
        tmp.replace(self.path)

    def paused(self) -> str | None:
        return self.read().get("paused")

    def pause(self, reason: str, now: datetime) -> None:
        self.write({**self.read(), "paused": reason, "paused_at": db.iso(now)})

    def resume(self) -> None:
        """Owner only (/resume)."""
        self.write({k: v for k, v in self.read().items() if k not in ("paused", "paused_at")})

    def week_cut(self) -> bool:
        return self.read().get("week_cut") is not None

    def cut_week(self, week: str) -> None:
        self.write({**self.read(), "week_cut": week})

    def week_ok(self, this_week: str) -> bool:
        """Owner says ok: lifts the weekly cut, but only once a new week has started."""
        st = self.read()
        if st.get("week_cut") in (None, this_week):
            return False
        self.write({k: v for k, v in st.items() if k != "week_cut"})
        return True


@dataclass
class KillSwitch:
    """Equity down 5% from the start of the night, 5 API errors in 1 min, or the owner's /flat:
    close everything at market, cancel all orders, MODE -> PAUSED, push the reason."""

    rules: RiskRules
    broker: Flattener
    state: DeskState
    push: Callable[[str, str], None]
    errors: ApiErrors = field(default_factory=ApiErrors)
    flat_asked: bool = False

    def check(self, now: datetime, equity: float, equity_start: float) -> str | None:
        if self.flat_asked:
            return "/flat from the owner"
        if equity_start > 0 and equity <= equity_start * (1 - self.rules.kill_drop / 100):
            return f"equity {(equity / equity_start - 1) * 100:.1f}% from the start of the night " \
                   f"(limit -{self.rules.kill_drop:g}%)"
        n = self.errors.count(now, self.rules.kill_api_window)
        if n >= self.rules.kill_api_n:
            return f"{n} API errors in {self.rules.kill_api_window.total_seconds() / 60:.0f} min"
        return None

    async def fire(self, reason: str, now: datetime) -> dict[str, Any]:
        """Cancel and close together, max kill_close_max_s. PAUSED is written even if the broker fails."""
        out: dict[str, Any] = {"reason": reason}
        try:
            cancelled, closed_ = await asyncio.wait_for(
                asyncio.gather(self.broker.cancel_all(), self.broker.close_all_market()), self.rules.kill_close_s)
            out.update(cancelled=cancelled, closed=closed_)
        except Exception as err:  # noqa: BLE001 - never hide it: push it, still pause
            out["error"] = f"{type(err).__name__}: {err}"
        finally:
            self.state.pause(reason, now)
            self.flat_asked = False
        msg = f"KILL SWITCH: {reason}. Closed {out.get('closed', '?')}, cancelled {out.get('cancelled', '?')}" \
              f" orders. MODE PAUSED until you send /resume." + (f" ERROR: {out['error']}" if "error" in out else "")
        log.error("kill switch fired", **out)
        self.push("problem", msg)
        return out



def week_check(state: DeskState, week: str, week_pnl_pct: float, r: RiskRules) -> str | None:
    """Week loss over 6%: the desk runs at size x0.5 until a new week starts and the owner says ok."""
    if week_pnl_pct <= -r.week_loss and not state.week_cut():
        state.cut_week(week)
        return f"week loss {week_pnl_pct:.1f}% (limit -{r.week_loss:g}%): size x{r.week_mult} until a new week " \
               f"and you say ok"
    return None
