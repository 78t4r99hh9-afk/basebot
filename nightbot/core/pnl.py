"""The one PnL formula (page 16). The dashboard, the pushes, the morning report, the journal and the replay all
call this; a test checks they agree to the cent.

    pnl = sum(sell_qty * sell_px) - sum(buy_qty * buy_px) - fees
    R   = pnl / risk_usd_at_entry
"""

from __future__ import annotations

from collections.abc import Iterable


def pnl(buys: Iterable[tuple[float, float]], sells: Iterable[tuple[float, float]], fees: float) -> float:
    """buys and sells as (qty, px)."""
    return sum(q * p for q, p in sells) - sum(q * p for q, p in buys) - fees


def r_multiple(pnl_usd: float, risk_usd: float) -> float:
    return pnl_usd / risk_usd if risk_usd > 0 else 0.0
