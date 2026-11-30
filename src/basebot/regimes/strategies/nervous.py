"""NERVOUS strategy: the CALM idea, much pickier and half the size.

Plain English (starting estimates from config.yaml):
  ENTRY  The regime is NERVOUS, the last bar closed above the highest price of the 20 bars
         before it, AND volatility has stopped rising (its percentile is not higher than
         2 bars ago).
  LIMITS At most 1 NERVOUS entry per token per 4 hours, and 2 across all tokens per day
         (enforced by the backtest/runner, which sees all tokens).
  STOP   3 x ATR below entry (wider).
  TRAIL  Once a bar closes 1.5 x ATR above entry, follow the highest close at
         (CALM trailing distance + 1) x ATR = 3.5 x ATR by default.
  EXIT   Trailing stop or stop; OR the regime turns FREE_FALL; OR 24 hours.
  SIZE   Half size: lose at most 0.25% of equity if the stop is hit.
"""

from __future__ import annotations

from basebot.reflex.bars import Bar
from basebot.regimes.strategies import Params, Plan, atr_price, breakout
from basebot.regimes.tagger import Regime, Tag


def plan(bars: list[Bar], tags: list[Tag], i: int, p: Params) -> Plan | None:
    if tags[i].regime is not Regime.NERVOUS or not breakout(bars, i, p.breakout_bars):
        return None
    now, before = (
        tags[i].measures.atr_percentile,
        tags[i - p.nervous_cooling_bars].measures.atr_percentile,
    )
    if now is None or before is None or now > before:
        return None
    last = bars[i - 1].close
    atr = atr_price(tags[i], last)
    if not atr:
        return None
    return Plan(
        strategy="NERVOUS",
        atr=atr,
        stop=last - p.nervous_stop_atr * atr,
        risk_mult=p.nervous_size_mult,
        max_hold_bars=p.max_hold_bars,
        trail_arm_atr=p.nervous_trail_arm_atr,
        trail_atr=p.trail_atr + p.nervous_extra_trail_atr,
        reason="breakout in NERVOUS with volatility no longer rising",
    )
