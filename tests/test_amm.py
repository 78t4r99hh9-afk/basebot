from __future__ import annotations

import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from basebot.data.models import TickData
from basebot.execution.amm import (
    InsufficientLiquidity,
    cl_amount_out,
    tick_sqrt_price,
    v2_amount_out,
)

POOL = "0x" + "b" * 40


def uniswap_v2_get_amount_out(a: int, r_in: int, r_out: int) -> int:
    """UniswapV2Library.getAmountOut, exact integer reference."""
    a_fee = a * 997
    return (a_fee * r_out) // (r_in * 1000 + a_fee)


@settings(max_examples=500)
@given(st.integers(10**6, 10**24), st.integers(10**12, 10**27), st.integers(10**12, 10**27))
def test_v2_matches_integer_reference(a: int, r_in: int, r_out: int) -> None:
    ref = uniswap_v2_get_amount_out(a, r_in, r_out)
    assume(ref > 10**6)
    assert v2_amount_out(a, r_in, r_out, 30) == pytest.approx(ref, rel=1e-9, abs=1)


@given(st.floats(1, 1e24), st.floats(1e6, 1e27), st.floats(1e6, 1e27), st.floats(0, 500))
def test_v2_no_free_lunch(a: float, r_in: float, r_out: float, fee: float) -> None:
    out = v2_amount_out(a, r_in, r_out, fee)
    assert 0 <= out <= r_out
    assert out <= a * r_out / r_in * (1 + 1e-12)  # never better than the mid price


def test_v2_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        v2_amount_out(0, 1, 1, 30)
    with pytest.raises(InsufficientLiquidity):
        v2_amount_out(1, 0, 1, 30)
    with pytest.raises(ValueError):
        v2_amount_out(1, 1, 1, 10_000)


# ---- concentrated liquidity --------------------------------------------------------


def single_range(l_: int = 10**21, lo: int = -100, hi: int = 100) -> TickData:
    return TickData(
        pool=POOL,
        spacing=10,
        covered_lo=-5120,
        covered_hi=7680,
        liquidity_net=((lo, l_), (hi, -l_)),
    )


def test_tick_sqrt_price() -> None:
    assert tick_sqrt_price(0) == 1
    assert tick_sqrt_price(200) == pytest.approx(math.sqrt(1.0001**200))


def test_cl_within_range_matches_closed_form() -> None:
    big_l, sp, a = 10**21, 1.0, 10**17
    # zero_for_one: sp' = L*sp / (L + a*sp); out = L*(sp - sp')
    sw = cl_amount_out(a, sp, big_l, 0, single_range(), True, 0)
    sp_new = big_l * sp / (big_l + a * sp)
    assert sw.amount_out == pytest.approx(big_l * (sp - sp_new))
    assert sw.ticks_crossed == 0
    # one_for_zero: sp' = sp + a/L; out = L*(1/sp - 1/sp')
    sw2 = cl_amount_out(a, sp, big_l, 0, single_range(), False, 0)
    assert sw2.amount_out == pytest.approx(big_l * (1 - 1 / (1 + a / big_l)))


def test_cl_fee_reduces_output_proportionally_for_small_trades() -> None:
    a = 10**12
    no_fee = cl_amount_out(a, 1.0, 10**21, 0, single_range(), True, 0).amount_out
    fee30 = cl_amount_out(a, 1.0, 10**21, 0, single_range(), True, 30).amount_out
    assert fee30 / no_fee == pytest.approx(0.997, rel=1e-6)


def test_cl_crossing_into_second_range() -> None:
    # liquidity L in [-100,100) and an extra 2L in [100, 300)
    big_l = 10**21
    td = TickData(
        pool=POOL,
        spacing=10,
        covered_lo=-5120,
        covered_hi=7680,
        liquidity_net=((-100, big_l), (100, 2 * big_l - big_l), (300, -2 * big_l)),
    )
    sb = tick_sqrt_price(100)
    leg1_in = big_l * (sb - 1.0)  # token1 needed to reach tick 100
    a = leg1_in * 1.5
    sw = cl_amount_out(a, 1.0, big_l, 0, td, False, 0)
    leg1_out = big_l * (1 - 1 / sb)
    rem = a - leg1_in
    sp2 = sb + rem / (2 * big_l)
    leg2_out = 2 * big_l * (1 / sb - 1 / sp2)
    assert sw.ticks_crossed == 1
    assert sw.amount_out == pytest.approx(leg1_out + leg2_out, rel=1e-9)


def test_cl_fails_closed_past_loaded_range() -> None:
    # after tick 100 liquidity is 0; enough input pushes to covered_hi -> refuse
    with pytest.raises(InsufficientLiquidity, match="tick range"):
        cl_amount_out(10**22, 1.0, 10**21, 0, single_range(), False, 30)


def test_cl_inconsistent_ticks_rejected() -> None:
    bad = TickData(
        pool=POOL,
        spacing=10,
        covered_lo=-5120,
        covered_hi=7680,
        liquidity_net=((100, -(10**22)),),
    )
    with pytest.raises(InsufficientLiquidity, match="negative"):
        cl_amount_out(10**21, 1.0, 10**21, 0, bad, False, 0)


@settings(max_examples=300)
@given(st.floats(1e9, 2e18), st.floats(1.0, 2.0), st.booleans(), st.floats(0, 100))
def test_cl_output_monotonic_and_concave(a: float, k: float, zfo: bool, fee: float) -> None:
    td = single_range()
    small = cl_amount_out(a, 1.0, 10**21, 0, td, zfo, fee).amount_out
    big = cl_amount_out(a * k, 1.0, 10**21, 0, td, zfo, fee).amount_out
    assert big >= small * (1 - 1e-12)  # more in, more out
    assert big / (a * k) <= small / a * (1 + 1e-9)  # average price only gets worse
    assert small <= a * (1 + 1e-12)  # at price 1, never better than the mid


@settings(max_examples=300)
@given(st.floats(1, 1e15), st.floats(1e18, 1e27), st.booleans())
def test_cl_tiny_trades_in_deep_pools_are_precise(a: float, big_l: float, zfo: bool) -> None:
    """Regression: the naive 1/sp - 1/sp' form lost ~1 bp to cancellation."""
    td = TickData(
        pool=POOL,
        spacing=10,
        covered_lo=-5120,
        covered_hi=7680,
        liquidity_net=((-100, int(big_l)), (100, -int(big_l))),
    )
    out = cl_amount_out(a, 1.0, big_l, 0, td, zfo, 0).amount_out
    assert out <= a * (1 + 1e-12)
    assert out == pytest.approx(a, rel=a / big_l * 4 + 1e-12)
