"""Exit ladder, trailing stop, time stop (page 15). Getting in is a moment, getting out is a process: the plan is
written the second the order fills and followed without second thoughts.

  Stop    -stop_atr x ATR      close all
  TP1     +tp1_atr x ATR       sell tp1_sell_pct of the entry size, stop -> entry + fees
  TP2     +tp2_atr x ATR       sell tp2_sell_pct of the entry size
  Runner  the rest             trail_atr below the highest close since TP2 (tighter after 04:30 and 06:15)
Time stop: no TP1 after 90 min: close half; after 150 min: close the rest. At 06:50 anything open is closed
(limit at bid) unless the owner set hold over. Stops only move up. One pure function, used live and in replay.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta
from typing import Any

from core.clock import to_local
from core.config import Config
from core.pnl import pnl, r_multiple


@dataclass(frozen=True)
class ExitRules:
    stop_atr: float
    tp1_atr: float
    tp1_pct: float
    tp2_atr: float
    tp2_pct: float
    trail_atr: float
    tight_at: time
    tight_atr: float
    tighter_at: time
    tighter_atr: float
    close_at: time
    half_after: timedelta
    all_after: timedelta
    half_pct: float
    riskoff_atr: float
    dump_pct: float
    reentry: timedelta
    hold_trail_atr: float
    hold_max: int
    night_start: time
    tz: str

    @classmethod
    def from_config(cls, cfg: Config) -> ExitRules:
        g = cfg.get

        def t(key: str) -> time:
            return time.fromisoformat(g(key))

        return cls(stop_atr=g("exits.stop_atr"), tp1_atr=g("exits.tp1_atr"), tp1_pct=g("exits.tp1_sell_pct"),
                   tp2_atr=g("exits.tp2_atr"), tp2_pct=g("exits.tp2_sell_pct"), trail_atr=g("exits.trail_atr"),
                   tight_at=t("exits.trail_tight_at"), tight_atr=g("exits.trail_tight_atr"),
                   tighter_at=t("exits.trail_tighter_at"), tighter_atr=g("exits.trail_tighter_atr"),
                   close_at=t("exits.close_all_at"), half_after=timedelta(minutes=g("exits.time_stop_half_min")),
                   all_after=timedelta(minutes=g("exits.time_stop_all_min")), half_pct=g("exits.time_stop_half_pct"),
                   riskoff_atr=g("exits.riskoff_stop_atr"), dump_pct=g("exits.whale_dump_close_pct"),
                   reentry=timedelta(minutes=g("exits.reentry_after_stop_min")),
                   hold_trail_atr=g("exits.hold_over_trail_atr"), hold_max=g("exits.hold_over_max"),
                   night_start=t("night.start"), tz=g("desk.timezone"))


@dataclass(frozen=True)
class Fill:
    step: str            # stop / TP1 / TP2 / trail / time / 06:50 / dump / p_win / signals
    qty: float
    px: float
    fee_usd: float
    ts: datetime


@dataclass(frozen=True)
class Pos:
    """One open position and its plan. qty0 = the entry size; qty = what is left."""

    coin: str
    entry: float
    qty0: float
    qty: float
    atr: float
    stop: float
    opened: datetime
    entry_fee: float
    fee_pct: float                       # per exit side (exits cross the spread: taker)
    lot: float = 0.0
    tp1: bool = False
    tp2: bool = False
    high_close: float = 0.0              # highest close since TP2
    hold_over: bool = False
    fills: tuple[Fill, ...] = ()
    stops: tuple[float, ...] = ()        # every stop it ever had, in order (they only go up)
    carry: float = 0.0                   # a part too small to sell: joins the next exit

    @property
    def planned_risk(self) -> float:
        """R's denominator: stop distance x size + the fees in and out."""
        first = self.stops[0] if self.stops else self.stop
        return (self.entry - first) * self.qty0 + self.entry_fee + self.qty0 * first * self.fee_pct / 100

    @property
    def pnl_usd(self) -> float:
        """Realised so far, with the whole entry fee (core.pnl, the one formula)."""
        return pnl([(sum(f.qty for f in self.fills), self.entry)], [(f.qty, f.px) for f in self.fills], self.fees)

    @property
    def fees(self) -> float:
        return self.entry_fee + sum(f.fee_usd for f in self.fills)

    @property
    def open(self) -> bool:
        return self.qty > 0

    @property
    def r(self) -> float:
        return r_multiple(self.pnl_usd, self.planned_risk)

    def level(self, k: float) -> float:
        return self.entry + k * self.atr


def new_position(coin: str, *, entry: float, qty: float, atr: float, opened: datetime, entry_fee: float,
                 fee_pct: float, r: ExitRules, lot: float = 0.0, stop: float | None = None) -> Pos:
    s = stop if stop is not None else entry - r.stop_atr * atr
    return Pos(coin, entry, qty, qty, atr, s, opened, entry_fee, fee_pct, lot, stops=(s,))


def lot_down(q: float, lot: float) -> float:
    return math.floor(q / lot + 1e-9) * lot if lot > 0 else q


def sell(p: Pos, step: str, want: float, px: float, ts: datetime) -> Pos:
    """Sell `want` (rounded to the lot); a part too small to sell joins the next exit."""
    want = min(want + p.carry, p.qty)
    q = p.qty if math.isclose(want, p.qty) else lot_down(want, p.lot)
    if q <= 0:
        return replace(p, carry=want)
    if p.qty - q < p.lot:                                   # what would be left can't be sold on its own
        q = p.qty
    f = Fill(step, q, px, q * px * p.fee_pct / 100, ts)
    return replace(p, qty=p.qty - q, fills=(*p.fills, f), carry=max(want - q, 0.0) if p.qty > q else 0.0)


def raise_stop(p: Pos, new: float) -> Pos:
    """Stops only move up, never down."""
    return replace(p, stop=new, stops=(*p.stops, new)) if new > p.stop else p


def trail_atr(now: datetime, p: Pos, r: ExitRules) -> float:
    if p.hold_over:
        return r.hold_trail_atr
    t = to_local(now, r.tz).time()
    in_morning = t < r.night_start
    if in_morning and t >= r.tighter_at:
        return r.tighter_atr
    if in_morning and t >= r.tight_at:
        return r.tight_atr
    return r.trail_atr


def step(p: Pos, bar: Any, now: datetime, r: ExitRules) -> Pos:
    """One closed candle (o, h, l, c) at `now` (its close time). Worst case first: if a candle reaches both the
    stop and a target, the stop counts. Fills: stop at min(open, stop) (a gap fills worse); targets at their level."""
    if not p.open:
        return p
    if bar.l <= p.stop:
        px = min(bar.o, p.stop)
        name = "trail" if p.tp2 else ("stop" if not p.tp1 else "stop at entry")
        return sell(replace(p, carry=0.0), name, p.qty, px, now)
    if not p.tp1 and bar.h >= p.level(r.tp1_atr):
        p = sell(p, "TP1", p.qty0 * r.tp1_pct / 100, p.level(r.tp1_atr), now)
        be = p.entry + p.entry_fee / p.qty0 + p.entry * p.fee_pct / 100     # entry + fees in and out, per coin
        p = raise_stop(replace(p, tp1=True), be)
    if p.tp1 and not p.tp2 and bar.h >= p.level(r.tp2_atr):
        p = sell(p, "TP2", p.qty0 * r.tp2_pct / 100, p.level(r.tp2_atr), now)
        p = replace(p, tp2=True, high_close=bar.c)
    if p.tp2 and p.open:
        p = replace(p, high_close=max(p.high_close, bar.c))
        p = raise_stop(p, p.high_close - trail_atr(now, p, r) * p.atr)
    return clock_rules(p, bar.c, now, r)


def clock_rules(p: Pos, px: float, now: datetime, r: ExitRules) -> Pos:
    """Time stop and the 06:50 close. px = the bid (limit at bid)."""
    if not p.open:
        return p
    t = to_local(now, r.tz).time()
    if t < r.night_start and t >= r.close_at and not p.hold_over:
        return sell(p, "06:50", p.qty, px, now)
    held = now - p.opened
    done = {f.step for f in p.fills}
    if not p.tp1 and held >= r.all_after:
        return sell(p, "time", p.qty, px, now)
    if not p.tp1 and held >= r.half_after and "time" not in done:
        return sell(p, "time", p.qty * r.half_pct / 100, px, now)
    return p


def signals(p: Pos, names: Sequence[str], px: float, now: datetime, r: ExitRules) -> Pos:
    """Exit signals from the pipeline: whale dump or a low p_win sell whale_dump_close_pct; regime to RISK-OFF:
    stop to riskoff_stop_atr under the price. Two or more at once: close all."""
    names = list(dict.fromkeys(names))
    if not names or not p.open:
        return p
    if len(names) >= 2:
        return sell(p, "signals", p.qty, px, now)
    name = names[0]
    if name == "regime":
        return raise_stop(p, px - r.riskoff_atr * p.atr)
    return sell(p, name, p.qty * r.dump_pct / 100, px, now)


@dataclass(frozen=True)
class ExitRecord:
    coin: str
    entry: float
    exits: str
    pnl_usd: float
    pnl_r: float
    fees: float
    held: str
    reason: str


def record(p: Pos) -> ExitRecord:
    last = p.fills[-1] if p.fills else None
    held = (last.ts - p.opened) if last else timedelta(0)
    h, m = divmod(int(held.total_seconds() // 60), 60)
    return ExitRecord(p.coin, p.entry, ", ".join(f"{f.step} {f.px:.6g}" for f in p.fills), round(p.pnl_usd, 2),
                      round(p.r, 2), round(p.fees, 2), f"{h} h {m} min", last.step if last else "")


def chat(p: Pos, f: Fill, prev_stop: float) -> str:
    part = f"{f.qty / p.qty0 * 100:.0f}%"
    gain = f.qty * (f.px - p.entry) - f.fee_usd
    line = f"EXIT {p.coin} {f.step} {part} @{f.px:.6g} {money(gain)}"
    if p.stop != prev_stop and f.step == "TP1":
        line += ", stop -> entry"
    if not p.open:
        line += f" total {money(p.pnl_usd)} ({p.r:+.2f}R)"
    return line


def money(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


@dataclass
class HoldOver:
    """/hold XYZ: the 06:50 close skips it, its trail stays at 1.0 ATR, it counts in tomorrow's risk. Max 1."""

    coins: set[str] = field(default_factory=set)

    def hold(self, coin: str, r: ExitRules) -> str:
        if coin not in self.coins and len(self.coins) >= r.hold_max:
            return f"refused: max {r.hold_max} hold over at a time ({', '.join(sorted(self.coins))})"
        self.coins.add(coin)
        return f"{coin} held over: 06:50 close skips it, trail {r.hold_trail_atr:g} ATR"
