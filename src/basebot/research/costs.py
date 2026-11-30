"""Per-side cost assumption for research, using the same components as live quotes.

History has no order book, so price impact uses the v2 small-trade approximation
against the pool's *current* liquidity (survivorship bias: see the report).
"""

from __future__ import annotations

from basebot.config import ExecutionConfig
from basebot.constants import BPS_PER_UNIT, SIDES_PER_ROUND_TRIP, V2_RESERVE_SIDES


def cost_bps_per_side(
    fee_bps: float,
    liquidity_usd: float,
    size_usd: float,
    ex: ExecutionConfig,
    measured_roundtrip_bps: float | None = None,
) -> float:
    """Model cost per side. If an on-chain round trip was measured (v4 pools, where
    hooks can add fees the fee field does not show), use whichever is worse."""
    if liquidity_usd <= 0:
        return float("inf")
    impact = size_usd / (liquidity_usd / V2_RESERVE_SIDES) * BPS_PER_UNIT
    haircut = ex.haircuts.mev_bps + ex.haircuts.latency_drift_bps
    gas = ex.gas.usd_per_swap / size_usd * BPS_PER_UNIT
    model = fee_bps + impact + haircut + gas
    if measured_roundtrip_bps is None:
        return model
    measured = measured_roundtrip_bps / SIDES_PER_ROUND_TRIP + haircut + gas
    return max(model, measured)


def net_return(entry: float, exit_: float, cost_bps: float) -> float:
    keep = 1 - cost_bps / BPS_PER_UNIT
    return exit_ / entry * keep * keep - 1
