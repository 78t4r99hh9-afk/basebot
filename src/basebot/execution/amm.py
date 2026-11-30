"""Swap simulation from on-chain pool state. Pure functions, raw token units.

v2: constant product with the pool's fee on the input.
Concentrated liquidity (Uniswap v3 / Slipstream / Pancake v3): walks initialized
ticks exactly as the pool would, crossing liquidityNet at each boundary. It fails
closed (InsufficientLiquidity) rather than extrapolate past the loaded tick range.
Float math: estimates, not wei-exact; the quoting layer adds conservative haircuts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from basebot.constants import BPS_PER_UNIT, TICK_BASE
from basebot.data.models import TickData


class InsufficientLiquidity(Exception):
    """The swap cannot be simulated with the data loaded: fail closed."""


def _fee_mult(fee_bps: float) -> float:
    if not 0 <= fee_bps < BPS_PER_UNIT:
        raise ValueError(f"fee out of range: {fee_bps}")
    return 1 - fee_bps / BPS_PER_UNIT


def v2_amount_out(amount_in: float, reserve_in: float, reserve_out: float, fee_bps: float) -> float:
    if amount_in <= 0:
        raise ValueError("amount_in must be positive")
    if reserve_in <= 0 or reserve_out <= 0:
        raise InsufficientLiquidity("empty reserves")
    a = amount_in * _fee_mult(fee_bps)
    # a / (r_in + a) <= 1 under float rounding, so output never exceeds the reserve.
    return reserve_out * (a / (reserve_in + a))


def tick_sqrt_price(tick: int) -> float:
    return math.sqrt(TICK_BASE**tick)


@dataclass(frozen=True)
class ClSwap:
    amount_out: float
    sqrt_price_end: float
    ticks_crossed: int


def cl_amount_out(
    amount_in: float,
    sqrt_price: float,
    liquidity: float,
    tick: int,
    ticks: TickData,
    zero_for_one: bool,
    fee_bps: float,
) -> ClSwap:
    """`sqrt_price` is sqrt(token1/token0) in raw units (sqrtPriceX96 / 2**96).
    zero_for_one: selling token0 for token1 (price falls)."""
    if amount_in <= 0:
        raise ValueError("amount_in must be positive")
    if sqrt_price <= 0 or liquidity < 0:
        raise InsufficientLiquidity("bad pool state")
    remaining = amount_in * _fee_mult(fee_bps)
    nets = dict(ticks.liquidity_net)
    if zero_for_one:
        bounds = sorted((t for t in nets if t <= tick), reverse=True)
        edge = ticks.covered_lo
    else:
        bounds = sorted(t for t in nets if t > tick)
        edge = ticks.covered_hi
    sp, big_l, out = sqrt_price, float(liquidity), 0.0
    for crossed, nxt in enumerate([*bounds, None]):
        target = tick_sqrt_price(nxt if nxt is not None else edge)
        if big_l > 0:
            # Difference forms avoid catastrophic cancellation when the move is tiny.
            if zero_for_one:
                max_in = big_l * (sp - target) / (sp * target)
                if remaining <= max_in:
                    sp_new = big_l * sp / (big_l + remaining * sp)
                    out_leg = big_l * remaining * sp * sp / (big_l + remaining * sp)
                    return ClSwap(out + out_leg, sp_new, crossed)
                out += big_l * (sp - target)
            else:
                max_in = big_l * (target - sp)
                if remaining <= max_in:
                    sp_new = sp + remaining / big_l
                    return ClSwap(out + remaining / (sp * sp_new), sp_new, crossed)
                out += big_l * (target - sp) / (sp * target)
            remaining -= max_in
        sp = target
        if nxt is None:
            raise InsufficientLiquidity("swap leaves the loaded tick range")
        big_l = big_l - nets[nxt] if zero_for_one else big_l + nets[nxt]
        if big_l < 0:
            raise InsufficientLiquidity("negative liquidity: inconsistent tick data")
    raise AssertionError("unreachable")
