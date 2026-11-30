"""RANGING strategy: mean reversion near the bottom edge of the range only.

Plain English (starting estimates from config.yaml; only the zone size may be tuned):
  RANGE  The highest and lowest CLOSE of the last 48 bars (12 hours).
  ENTRY  The regime is RANGING, the last bar's low touched the bottom 15% of the range,
         and the last bar closed higher than it opened (bounced), still in the bottom half.
  STOP   1 x ATR below the range low (tight).
  EXIT   A bar closes at or above the middle of the range (sell at next open);
         OR the stop is hit; OR 4 hours have passed (sell at next open).
         Also exits if the regime turns FREE_FALL.
  SIZE   Full size: lose at most 0.5% of equity if the stop is hit.
"""

from __future__ import annotations

import statistics

from basebot.reflex.bars import Bar
from basebot.regimes.strategies import Params, Plan, atr_price
from basebot.regimes.tagger import Regime, Tag


def plan(bars: list[Bar], tags: list[Tag], i: int, p: Params) -> Plan | None:
    if tags[i].regime is not Regime.RANGING or i <= p.ranging_range_bars:
        return None
    closes = [b.close for b in bars[i - p.ranging_range_bars : i]]
    lo, hi = min(closes), max(closes)
    width = hi - lo
    last = bars[i - 1]
    if width <= 0:
        return None
    mid = statistics.fmean((lo, hi))  # middle of the range
    touched = last.low <= lo + width * p.zone_pct / 100
    bounced = last.close > last.open and last.close < mid
    atr = atr_price(tags[i], last.close)
    if not (touched and bounced and atr):
        return None
    return Plan(
        strategy="RANGING",
        atr=atr,
        stop=lo - p.ranging_stop_atr * atr,
        risk_mult=1.0,
        target=mid,
        max_hold_bars=p.ranging_max_hold_bars,
        reason=f"bounce off bottom {p.zone_pct:g}% of 12h range",
    )
