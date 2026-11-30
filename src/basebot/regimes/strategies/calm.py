"""CALM strategy: trend following with a trailing stop.

Plain English (starting estimates from config.yaml; the breakout length and trailing
distance are the only numbers the walk-forward may tune):
  ENTRY  The regime is CALM, and the last bar closed above the highest price of the 20 bars
         before it (a breakout in an uptrend).
  STOP   2 x ATR below the entry price, set at the moment of entry.
  TRAIL  Once a bar closes 1 x ATR or more above entry, the stop follows the highest close
         at a distance of 2.5 x ATR. It only ever moves up.
  EXIT   Trailing stop or stop hit; OR the regime turns FREE_FALL (sell at next open);
         OR 24 hours have passed (sell at next open).
  SIZE   Full size: lose at most 0.5% of equity if the stop is hit.
"""

from __future__ import annotations

from basebot.reflex.bars import Bar
from basebot.regimes.strategies import Params, Plan, atr_price, breakout
from basebot.regimes.tagger import Regime, Tag


def plan(bars: list[Bar], tags: list[Tag], i: int, p: Params) -> Plan | None:
    if tags[i].regime is not Regime.CALM or not breakout(bars, i, p.breakout_bars):
        return None
    last = bars[i - 1].close
    atr = atr_price(tags[i], last)
    if not atr:
        return None
    return Plan(
        strategy="CALM",
        atr=atr,
        stop=last - p.calm_stop_atr * atr,
        risk_mult=1.0,
        max_hold_bars=p.max_hold_bars,
        trail_arm_atr=p.calm_trail_arm_atr,
        trail_atr=p.trail_atr,
        reason=f"breakout above {p.breakout_bars}-bar high in CALM",
    )
