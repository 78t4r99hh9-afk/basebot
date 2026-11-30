"""Property tests: no input combination lets an order through that breaks a limit."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from basebot.config import RiskConfig, load_risk_config
from basebot.risk import RiskEngine
from basebot.types import Action, Decision, MarketQuote, Portfolio, ReasonCode, RiskState
from tests.conftest import NOW, RISK_YAML, TOKEN_A, TOKEN_B, TOKEN_C, TOKEN_D

CFG: RiskConfig = load_risk_config(RISK_YAML)
ENGINE = RiskEngine(CFG)
Scenario = tuple[Decision, Portfolio, RiskState, MarketQuote]
TOKENS = [TOKEN_A, TOKEN_B, TOKEN_C, TOKEN_D]

usd = st.floats(min_value=0, max_value=50_000, allow_nan=False, allow_infinity=False)
pos_usd = st.floats(min_value=0.01, max_value=2_000, allow_nan=False, allow_infinity=False)


@st.composite
def scenario(draw: st.DrawFn) -> Scenario:
    action = draw(st.sampled_from([Action.BUY, Action.SELL]))
    token = draw(st.sampled_from(TOKENS))
    d = Decision(
        action=action,
        token=token,
        size_usd=draw(usd),
        confidence=draw(st.floats(0, 1)),
        calibrated=draw(st.booleans()),
        reason_code=ReasonCode.MOMENTUM_ENTRY,
    )
    held = draw(st.dictionaries(st.sampled_from(TOKENS), pos_usd, max_size=4))
    p = Portfolio(equity_usd=draw(st.floats(-1_000, 20_000, allow_nan=False)), positions_usd=held)
    peak = draw(st.floats(1, 20_000))
    s = RiskState(
        peak_equity_usd=peak,
        day=NOW.date(),
        day_start_equity_usd=draw(st.floats(1, 20_000)),
        drawdown_halted=draw(st.booleans()),
    )
    q = MarketQuote(
        token=draw(st.sampled_from([token, token, token, TOKEN_A])),
        pool_liquidity_usd=draw(st.floats(1, 5_000_000)),
        est_slippage_bps=draw(st.floats(0, 2_000)),
        observed_at=NOW - timedelta(seconds=draw(st.floats(-2, 20))),
    )
    return d, p, s, q


@settings(max_examples=3000, deadline=None)
@given(scenario())
def test_approved_orders_respect_every_limit(sc: Scenario) -> None:
    d, p, s, q = sc
    v = ENGINE.evaluate(d, p, s, q, NOW)
    if not v.approved:
        assert v.size_usd == 0 and v.rejections
        return

    assert v.size_usd == d.size_usd > 0
    assert q.token == d.token
    age = (NOW - q.observed_at).total_seconds()
    assert 0 <= age <= CFG.max_quote_age_seconds
    assert d.token is not None

    if d.action is Action.SELL:
        assert d.size_usd <= p.positions_usd[d.token]
        assert q.est_slippage_bps <= CFG.exit_max_slippage_bps
        return

    eq = p.equity_usd
    assert eq > 0
    assert not s.drawdown_halted
    assert eq > s.peak_equity_usd * (1 - CFG.max_drawdown_pct / 100)
    assert eq > s.day_start_equity_usd * (1 - CFG.max_daily_loss_pct / 100)
    assert d.calibrated and d.confidence >= CFG.min_confidence
    assert p.positions_usd.get(d.token, 0) + d.size_usd <= eq * CFG.max_position_pct / 100
    assert p.exposure_usd + d.size_usd <= eq * CFG.max_total_exposure_pct / 100
    assert len(set(p.positions_usd) | {d.token}) <= CFG.max_open_positions
    assert d.size_usd <= q.pool_liquidity_usd * CFG.max_position_vs_pool_pct / 100
    assert q.est_slippage_bps <= CFG.max_slippage_bps


@settings(max_examples=1000, deadline=None)
@given(scenario(), st.floats(0.0, 1.0))
def test_smaller_buy_never_flips_to_rejected(sc: Scenario, frac: float) -> None:
    d, p, s, q = sc
    if d.action is not Action.BUY:
        return
    if not ENGINE.evaluate(d, p, s, q, NOW).approved:
        return
    smaller = d.model_copy(update={"size_usd": d.size_usd * frac})
    if smaller.size_usd > 0:
        assert ENGINE.evaluate(smaller, p, s, q, NOW).approved


@settings(max_examples=500, deadline=None)
@given(scenario())
def test_evaluate_is_deterministic(sc: Scenario) -> None:
    d, p, s, q = sc
    assert ENGINE.evaluate(d, p, s, q, NOW) == ENGINE.evaluate(d, p, s, q, NOW)


@settings(max_examples=1000, deadline=None)
@given(st.lists(st.floats(1, 30_000), min_size=1, max_size=50))
def test_drawdown_latch_never_clears_on_its_own(path: list[float]) -> None:
    s = ENGINE.initial_state(NOW)
    latched = False
    for i, eq in enumerate(path):
        s = ENGINE.mark(s, eq, NOW + timedelta(hours=i))
        latched = latched or s.drawdown_halted
        assert s.drawdown_halted == latched
