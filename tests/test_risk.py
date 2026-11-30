from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from basebot.risk import RiskEngine, reset_drawdown_halt
from basebot.types import (
    Action,
    Decision,
    MarketQuote,
    Portfolio,
    ReasonCode,
    RejectCode,
    RiskState,
    Verdict,
)
from tests.conftest import NOW, TOKEN_A, TOKEN_B, TOKEN_C, TOKEN_D


def buy(token: str = TOKEN_A, size: float = 50, conf: float = 0.7, cal: bool = True) -> Decision:
    return Decision(
        action=Action.BUY,
        token=token,
        size_usd=size,
        confidence=conf,
        calibrated=cal,
        reason_code=ReasonCode.MOMENTUM_ENTRY,
    )


def sell(token: str = TOKEN_A, size: float = 50, conf: float = 0.0) -> Decision:
    return Decision(
        action=Action.SELL,
        token=token,
        size_usd=size,
        confidence=conf,
        calibrated=False,
        reason_code=ReasonCode.STOP_LOSS,
    )


def quote(
    token: str = TOKEN_A, liq: float = 1_000_000, slip: float = 50, age_s: float = 1
) -> MarketQuote:
    return MarketQuote(
        token=token,
        pool_liquidity_usd=liq,
        est_slippage_bps=slip,
        observed_at=NOW - timedelta(seconds=age_s),
    )


def pf(equity: float = 10_000, **pos: float) -> Portfolio:
    tokens = {"a": TOKEN_A, "b": TOKEN_B, "c": TOKEN_C, "d": TOKEN_D}
    return Portfolio(equity_usd=equity, positions_usd={tokens[k]: v for k, v in pos.items()})


def run(
    engine: RiskEngine,
    d: Decision,
    p: Portfolio | None = None,
    q: MarketQuote | None = None,
    state: RiskState | None = None,
    now: datetime = NOW,
) -> Verdict:
    p = p or pf()
    s = state or engine.initial_state(NOW)
    q = q if q is not None else quote(d.token or TOKEN_A)
    return engine.evaluate(d, p, s, q, now)


# ---- happy path and HOLD ---------------------------------------------------


def test_clean_buy_approved(engine: RiskEngine) -> None:
    v = run(engine, buy())
    assert v.approved and v.size_usd == 50 and v.rejections == ()


def test_hold_always_approved_size_zero(engine: RiskEngine) -> None:
    d = Decision(
        action=Action.HOLD,
        token=None,
        size_usd=0,
        confidence=0,
        calibrated=False,
        reason_code=ReasonCode.NO_SIGNAL,
    )
    halted = engine.initial_state(NOW).model_copy(update={"drawdown_halted": True})
    v = engine.evaluate(d, pf(), halted, None, NOW)
    assert v.approved and v.size_usd == 0


# ---- each BUY limit, at and just past the boundary -------------------------


def test_position_limit_boundary(engine: RiskEngine) -> None:
    assert run(engine, buy(size=100)).approved  # 1% of 10k
    v = run(engine, buy(size=100.01))
    assert RejectCode.POSITION_LIMIT in v.rejections


def test_position_limit_counts_existing(engine: RiskEngine) -> None:
    v = run(engine, buy(size=60), p=pf(a=50))
    assert RejectCode.POSITION_LIMIT in v.rejections
    assert run(engine, buy(size=50), p=pf(a=50)).approved


def test_exposure_limit(engine: RiskEngine) -> None:
    # positions may exceed today's per-token cap after price moves; exposure is checked separately
    p2 = pf(b=50, c=100, d=300)  # 450 of 500 cap
    assert run(engine, buy(TOKEN_B, size=50), p=p2).approved  # 500 total, at cap
    v = run(engine, buy(TOKEN_B, size=50.01), p=p2)
    assert RejectCode.EXPOSURE_LIMIT in v.rejections


def test_max_open_positions(engine: RiskEngine) -> None:
    p = pf(b=10, c=10, d=10)
    v = run(engine, buy(TOKEN_A, size=10), p=p)
    assert v.rejections == (RejectCode.MAX_OPEN_POSITIONS,)
    assert run(engine, buy(TOKEN_B, size=10), p=p).approved  # adding to existing is fine


def test_confidence_floor(engine: RiskEngine) -> None:
    assert run(engine, buy(conf=0.60)).approved
    assert run(engine, buy(conf=0.5999)).rejections == (RejectCode.LOW_CONFIDENCE,)


def test_uncalibrated_rejected_even_if_high(engine: RiskEngine) -> None:
    v = run(engine, buy(conf=0.99, cal=False))
    assert v.rejections == (RejectCode.UNCALIBRATED_CONFIDENCE,)


def test_slippage_cap(engine: RiskEngine) -> None:
    assert run(engine, buy(), q=quote(slip=150)).approved
    assert run(engine, buy(), q=quote(slip=150.1)).rejections == (RejectCode.SLIPPAGE_LIMIT,)


def test_pool_size_cap(engine: RiskEngine) -> None:
    assert run(engine, buy(size=50), q=quote(liq=5_000)).approved  # 1% of 5k = 50
    v = run(engine, buy(size=50), q=quote(liq=4_999))
    assert v.rejections == (RejectCode.POOL_SIZE_LIMIT,)


def test_zero_size_buy_rejected(engine: RiskEngine) -> None:
    assert RejectCode.ZERO_SIZE in run(engine, buy(size=0)).rejections


def test_non_positive_equity(engine: RiskEngine) -> None:
    v = run(engine, buy(), p=pf(equity=0))
    assert RejectCode.NON_POSITIVE_EQUITY in v.rejections


def test_all_failures_reported(engine: RiskEngine) -> None:
    v = run(engine, buy(size=1000, conf=0.1), q=quote(liq=100, slip=999))
    assert set(v.rejections) >= {
        RejectCode.POSITION_LIMIT,
        RejectCode.EXPOSURE_LIMIT,
        RejectCode.LOW_CONFIDENCE,
        RejectCode.POOL_SIZE_LIMIT,
        RejectCode.SLIPPAGE_LIMIT,
    }
    assert v.size_usd == 0


# ---- quote checks ----------------------------------------------------------


def test_missing_quote(engine: RiskEngine) -> None:
    v = engine.evaluate(buy(), pf(), engine.initial_state(NOW), None, NOW)
    assert v.rejections == (RejectCode.QUOTE_MISSING,)


def test_quote_token_mismatch(engine: RiskEngine) -> None:
    assert RejectCode.QUOTE_TOKEN_MISMATCH in run(engine, buy(), q=quote(TOKEN_B)).rejections


def test_stale_and_future_quotes(engine: RiskEngine) -> None:
    assert run(engine, buy(), q=quote(age_s=5)).approved
    assert run(engine, buy(), q=quote(age_s=5.01)).rejections == (RejectCode.QUOTE_STALE,)
    assert run(engine, buy(), q=quote(age_s=-1)).rejections == (RejectCode.QUOTE_FROM_FUTURE,)


def test_naive_now_rejected(engine: RiskEngine) -> None:
    v = run(engine, buy(), now=NOW.replace(tzinfo=None))
    assert v.rejections == (RejectCode.BAD_TIMESTAMP,)


def test_state_from_previous_day_rejected(engine: RiskEngine) -> None:
    stale = engine.initial_state(NOW - timedelta(days=1))
    v = run(engine, buy(), state=stale)
    assert RejectCode.STATE_NOT_CURRENT in v.rejections


# ---- drawdown halt (latched, manual reset) ---------------------------------


def test_drawdown_latches_and_survives_recovery_and_day_roll(engine: RiskEngine) -> None:
    s = engine.initial_state(NOW)
    s = engine.mark(s, 11_000, NOW)  # new peak
    assert s.peak_equity_usd == 11_000
    s = engine.mark(s, 9_900, NOW)  # exactly 10% below 11k
    assert s.drawdown_halted and s.drawdown_halted_at == NOW

    tomorrow = NOW + timedelta(days=1)
    s = engine.mark(s, 12_000, tomorrow)  # full recovery, new UTC day
    assert s.drawdown_halted
    assert s.peak_equity_usd == 11_000  # peak frozen while halted
    q = quote().model_copy(update={"observed_at": tomorrow})
    v = run(engine, buy(), p=pf(12_000), state=s, now=tomorrow, q=q)
    assert v.rejections == (RejectCode.DRAWDOWN_HALT,)


def test_drawdown_live_check_without_mark(engine: RiskEngine) -> None:
    s = engine.initial_state(NOW)  # peak 10k, not latched
    v = run(engine, buy(size=10), p=pf(9_000), state=s)
    assert RejectCode.DRAWDOWN_HALT in v.rejections


def test_manual_reset(engine: RiskEngine) -> None:
    s = engine.mark(engine.initial_state(NOW), 8_900, NOW)
    assert s.drawdown_halted
    with pytest.raises(ValueError):
        reset_drawdown_halt(s, 8_900, operator="  ")
    r = reset_drawdown_halt(s, 8_900, operator="me")
    assert not r.drawdown_halted and r.peak_equity_usd == 8_900 and r.drawdown_reset_by == "me"


# ---- daily loss halt (auto-clears next UTC day) ----------------------------


def test_daily_loss_halt_and_next_day_clear(engine: RiskEngine) -> None:
    s = engine.mark(engine.initial_state(NOW), 9_900, NOW)  # -1%
    assert not s.drawdown_halted
    v = run(engine, buy(size=10), p=pf(9_900), state=s)
    assert v.rejections == (RejectCode.DAILY_LOSS_HALT,)
    assert run(engine, buy(size=10), p=pf(9_901), state=s).approved

    tomorrow = NOW.replace(hour=0, minute=0, second=1) + timedelta(days=1)
    s2 = engine.mark(s, 9_900, tomorrow)
    assert s2.day_start_equity_usd == 9_900
    q = quote().model_copy(update={"observed_at": tomorrow})
    assert run(engine, buy(size=10), p=pf(9_900), state=s2, q=q, now=tomorrow).approved


def test_mark_rejects_clock_going_backwards(engine: RiskEngine) -> None:
    s = engine.initial_state(NOW)
    with pytest.raises(ValueError):
        engine.mark(s, 10_000, NOW - timedelta(days=1))


# ---- SELL policy ------------------------------------------------------------


def test_sell_bypasses_halts_and_confidence(engine: RiskEngine) -> None:
    s = engine.mark(engine.initial_state(NOW), 8_000, NOW)
    assert s.drawdown_halted
    v = run(engine, sell(size=50), p=pf(8_000, a=80), state=s, q=quote(slip=400))
    assert v.approved and v.size_usd == 50


def test_sell_requires_position_and_size(engine: RiskEngine) -> None:
    assert run(engine, sell()).rejections == (RejectCode.NO_POSITION,)
    v = run(engine, sell(size=81), p=pf(a=80))
    assert v.rejections == (RejectCode.SELL_EXCEEDS_POSITION,)


def test_sell_exit_slippage_cap(engine: RiskEngine) -> None:
    assert run(engine, sell(), p=pf(a=80), q=quote(slip=500)).approved
    v = run(engine, sell(), p=pf(a=80), q=quote(slip=501))
    assert v.rejections == (RejectCode.SLIPPAGE_LIMIT,)


def test_sell_needs_fresh_quote(engine: RiskEngine) -> None:
    v = run(engine, sell(), p=pf(a=80), q=quote(age_s=60))
    assert v.rejections == (RejectCode.QUOTE_STALE,)


# ---- typed-message validation ----------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": Action.HOLD, "token": None, "size_usd": 5},
        {"action": Action.BUY, "token": None, "size_usd": 5},
        {"action": Action.BUY, "token": "0x123", "size_usd": 5},
        {"action": Action.BUY, "token": TOKEN_A, "size_usd": -1},
        {"action": Action.BUY, "token": TOKEN_A, "size_usd": float("nan")},
        {"action": Action.BUY, "token": TOKEN_A, "size_usd": 5, "confidence": 1.5},
    ],
)
def test_bad_decisions_rejected(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "confidence": 0.7,
        "calibrated": True,
        "reason_code": ReasonCode.NO_SIGNAL,
    }
    with pytest.raises(ValueError):
        Decision(**(base | kwargs))


def test_address_normalized() -> None:
    d = buy(token="0x" + "A" * 40)
    assert d.token == TOKEN_A


def test_naive_quote_timestamp_rejected() -> None:
    with pytest.raises(ValueError):
        MarketQuote(
            token=TOKEN_A,
            pool_liquidity_usd=1,
            est_slippage_bps=1,
            observed_at=NOW.replace(tzinfo=None),
        )


def test_verdict_invariants() -> None:
    with pytest.raises(ValueError):
        Verdict(decision=buy(), approved=True, size_usd=1, rejections=(RejectCode.ZERO_SIZE,))
    with pytest.raises(ValueError):
        Verdict(decision=buy(), approved=False, size_usd=1, rejections=(RejectCode.ZERO_SIZE,))
    with pytest.raises(ValueError):
        Verdict(decision=buy(), approved=False, size_usd=0, rejections=())
