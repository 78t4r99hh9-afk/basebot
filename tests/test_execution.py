from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from basebot.config import (
    ConfigError,
    RiskConfig,
    load_data_config,
    load_execution_config,
    load_risk_config,
    parse_execution_config,
)
from basebot.data.http import RateLimiter
from basebot.data.models import SafetyReport, Window
from basebot.data.rpc import BaseRpcClient
from basebot.data.safety import SafetyService
from basebot.data.snapshot import PoolSnapshot, SnapshotIssue
from basebot.execution.broker import BrokerReject, ExecutionRejected, PaperBroker
from basebot.execution.ledger import FillRecord, Ledger, LedgerError
from basebot.execution.quote import QuoteError, Quoter, Side
from basebot.execution.trader import PaperTrader
from basebot.risk import RiskEngine, reset_drawdown_halt
from basebot.types import Action, Decision, ReasonCode, RejectCode, Verdict
from tests.conftest import NOW, REPO, RISK_YAML
from tests.fakes import (
    MEME,
    POOL_CL,
    POOL_ROGUE,
    POOL_V2,
    WETH,
    FakeChain,
    FakeClock,
    standard_contracts,
)

DATA = load_data_config(REPO / "config/data.yaml")
RISK = load_risk_config(RISK_YAML)
EX = load_execution_config(REPO / "config/execution.yaml")
WETH_USD = 3000.0


# ---- fixtures ------------------------------------------------------------------------


def make_rpc(chain: FakeChain, clk: FakeClock) -> BaseRpcClient:
    lim = RateLimiter(10**6, 10**6, clk)  # tests are not about rate limits
    return BaseRpcClient(DATA.base_rpc, chain, lim)


def snapshot(pool: str, meme_per_weth_mid: float, clk: FakeClock, **over: Any) -> PoolSnapshot:
    """A complete snapshot. price_native = WETH per MEME."""
    px_native = 1 / meme_per_weth_mid
    base: dict[str, Any] = dict(
        pool=pool,
        token=MEME,
        quote_token=WETH,
        symbol="MEME",
        kind=None,
        observed_at=clk.now(),
        block=1,
        price_usd=px_native * WETH_USD,
        price_native_dex=px_native,
        price_native_chain=px_native,
        price_deviation_pct=0.0,
        liquidity_usd=1_000_000.0,
        fdv_usd=None,
        created_at=clk.now() - timedelta(days=3),
        volume_usd={Window.H24: 1_000_000.0},
        price_change_pct={},
        buys={Window.H1: 50},
        sells={Window.H1: 50},
        state=None,
        issues=(),
    )
    return PoolSnapshot(**(base | over))


def clean_report(clk: FakeClock, **over: Any) -> SafetyReport:
    base: dict[str, Any] = dict(
        token=MEME,
        checked_at=clk.now(),
        sources=("goplus", "honeypot.is"),
        flags=frozenset(),
        unknown=frozenset(),
        buy_tax_pct=0.0,
        sell_tax_pct=0.0,
        top10_holder_pct=20.0,
        owner_pct=0.0,
        creator_pct=0.0,
        holder_count=5000,
    )
    return SafetyReport(**(base | over))


class Env:
    def __init__(self, tmp: Path, risk: RiskConfig = RISK, **chain_kw: Any) -> None:
        self.clk = FakeClock(NOW)
        self.chain = FakeChain(standard_contracts(**chain_kw))
        self.rpc = make_rpc(self.chain, self.clk)
        self.infos, errs = self.rpc.describe_many([POOL_V2, POOL_CL, POOL_ROGUE])
        assert not errs
        self.risk = risk
        self.ledger = Ledger.open(tmp / "paper.sqlite", risk.starting_equity_paper, NOW)
        self.quoter = Quoter(self.rpc, EX, self.clk)
        self.safety = SafetyService([], self.clk, risk.screens)
        self.safety._cache[MEME] = clean_report(self.clk)
        self.broker = PaperBroker(self.ledger, self.clk, risk)
        self.trader = PaperTrader(
            risk, RiskEngine(risk), self.quoter, self.broker, self.ledger, self.safety, self.clk
        )

    def snap(self, pool: str = POOL_V2, **over: Any) -> PoolSnapshot:
        mid = 5.0 if pool == POOL_V2 else 1.0  # MEME per WETH
        return snapshot(pool, mid, self.clk, **over)


def decision(action: Action, size: float, conf: float = 0.8, cal: bool = True) -> Decision:
    return Decision(
        action=action,
        token=MEME if action is not Action.HOLD else None,
        size_usd=size,
        confidence=conf,
        calibrated=cal,
        reason_code=ReasonCode.MOMENTUM_ENTRY if action is Action.BUY else ReasonCode.STOP_LOSS,
    )


# ---- config -----------------------------------------------------------------------------


def test_execution_config_strict() -> None:
    raw = (REPO / "config/execution.yaml").read_text()
    with pytest.raises(ConfigError):
        parse_execution_config(raw.replace("mev_bps: 50", "mev_bps: -1"))
    with pytest.raises(ConfigError):
        parse_execution_config(raw + "\nsurprise: 1\n")


# ---- quoter ---------------------------------------------------------------------------


def test_v2_buy_quote_decomposition(tmp_path: Path) -> None:
    e = Env(tmp_path)
    q = e.quoter.quote_buy(e.snap(), e.infos[POOL_V2], 100.0, 2.0)
    assert q.side is Side.BUY and q.token == MEME and q.requested_usd == 100.0
    assert q.fee_bps == 30 and q.tax_bps == 200 and q.haircut_bps == 70
    assert q.input_value_usd == pytest.approx(100.0)
    # tiny trade in a deep pool: impact ~0, so all-in ~= fee + tax + haircut + gas
    assert q.impact_bps == pytest.approx(0, abs=1)
    expected = 1 - (1 - 0.003) * (1 - 0.02) * (1 - 0.007) + 0.10 / 100
    assert q.total_cost_bps == pytest.approx(expected * 10_000, abs=1)
    mq = q.market_quote()
    assert mq.est_slippage_bps == q.total_cost_bps and mq.token == MEME


def test_cl_quotes_both_directions(tmp_path: Path) -> None:
    e = Env(tmp_path)
    info = e.infos[POOL_CL]
    b = e.quoter.quote_buy(e.snap(POOL_CL), info, 100.0, 0.0)
    s = e.quoter.quote_sell(e.snap(POOL_CL), info, b.meme_qty, 0.0, 99.0)
    for q in (b, s):
        assert q.fee_bps == 30 and q.total_cost_bps > 0 and q.ticks_crossed == 0
    assert s.amount_out < b.amount_in  # round trip loses money


def test_cl_quote_fails_closed_when_trade_exhausts_liquidity(tmp_path: Path) -> None:
    e = Env(tmp_path)
    with pytest.raises(QuoteError, match="insufficient liquidity"):
        e.quoter.quote_buy(e.snap(POOL_CL), e.infos[POOL_CL], 1e9, 0.0)


def test_unvalidated_factory_refused(tmp_path: Path) -> None:
    e = Env(tmp_path)
    snap = e.snap(POOL_ROGUE)
    with pytest.raises(QuoteError, match="validated"):
        e.quoter.quote_buy(snap, e.infos[POOL_ROGUE], 100.0, 0.0)


def test_quote_rejects_mismatch_and_missing_state(tmp_path: Path) -> None:
    e = Env(tmp_path)
    with pytest.raises(QuoteError, match="does not match"):
        e.quoter.quote_buy(e.snap(POOL_V2), e.infos[POOL_CL], 100.0, 0.0)
    with pytest.raises(QuoteError, match="USD"):
        e.quoter.quote_buy(e.snap(price_usd=None), e.infos[POOL_V2], 100.0, 0.0)
    del e.chain.contracts[(POOL_V2, "0x0902f1ac")]
    with pytest.raises(QuoteError, match="state unavailable"):
        e.quoter.quote_buy(e.snap(), e.infos[POOL_V2], 100.0, 0.0)


def test_thin_pool_exceeds_slippage_cap(tmp_path: Path) -> None:
    e = Env(tmp_path, v2_reserves=(5_000 * 10**18, 1 * 10**18))  # ~$3k of WETH
    q = e.quoter.quote_buy(e.snap(), e.infos[POOL_V2], 100.0, 0.0)
    assert q.impact_bps > 100 and q.total_cost_bps > RISK.max_slippage_bps


# ---- ledger -------------------------------------------------------------------------------


def _fill(side: str, qty: float, cash: float, ts: Any = NOW) -> FillRecord:
    return FillRecord(
        ts=ts,
        token=MEME,
        pool=POOL_V2,
        side=side,
        qty=qty,
        cash_delta_usd=cash,
        notional_usd=abs(cash),
        realized_pnl_usd=None,
        gas_usd=0.1,
        fee_bps=30,
        impact_bps=1,
        tax_bps=0,
        haircut_bps=70,
        total_cost_bps=110,
        out_sim=qty,
        out_credited=qty,
        block=1,
        reason_code="momentum_entry",
        confidence=0.8,
    )


def test_ledger_buy_partial_sell_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "l.sqlite"
    led = Ledger.open(path, 10_000, NOW)
    led.apply_fill(_fill("buy", 100, -100.1), mark_usd=1.0)
    assert led.cash_usd() == pytest.approx(9_899.9)
    led.apply_fill(_fill("sell", 40, 50.0), mark_usd=1.2)
    pos = led.positions()[MEME]
    assert pos.qty == pytest.approx(60) and pos.cost_usd == pytest.approx(60.06)
    assert led.fills()[-1].realized_pnl_usd == pytest.approx(50.0 - 40.04)
    led.close()
    again = Ledger.open(path, 999_999, NOW)  # starting cash ignored on reopen
    assert again.cash_usd() == pytest.approx(9_949.9)
    again.apply_fill(_fill("sell", 60, 70.0), mark_usd=1.2)
    assert MEME not in again.positions()


def test_ledger_rolls_back_on_violation(tmp_path: Path) -> None:
    led = Ledger.open(tmp_path / "l.sqlite", 100, NOW)
    with pytest.raises(LedgerError, match="negative"):
        led.apply_fill(_fill("buy", 1, -100.5), mark_usd=1)
    with pytest.raises(LedgerError, match="exceeds"):
        led.apply_fill(_fill("sell", 1, 1), mark_usd=1)
    assert led.cash_usd() == 100 and not led.positions() and not led.fills()


def test_ledger_stale_marks_value_zero(tmp_path: Path) -> None:
    led = Ledger.open(tmp_path / "l.sqlite", 1_000, NOW)
    led.apply_fill(_fill("buy", 100, -100), mark_usd=1.0)
    fresh = led.portfolio(NOW, timedelta(minutes=30))
    assert fresh.equity_usd == pytest.approx(1_000)
    stale = led.portfolio(NOW + timedelta(minutes=31), timedelta(minutes=30))
    assert stale.equity_usd == pytest.approx(900) and stale.positions_usd == {}


def test_ledger_schema_version_guard(tmp_path: Path) -> None:
    path = tmp_path / "l.sqlite"
    led = Ledger.open(path, 1, NOW)
    led.conn.execute("UPDATE meta SET value='999' WHERE key='schema_version'")
    led.close()
    with pytest.raises(LedgerError, match="schema"):
        Ledger.open(path, 1, NOW)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.floats(0.01, 0.99)), max_size=30))
def test_ledger_cash_conservation(ops: list[tuple[bool, float]]) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        led = Ledger.open(Path(d) / "l.sqlite", 1_000, NOW)
        total = 0.0
        for is_buy, frac in ops:
            held = led.positions().get(MEME)
            try:
                if is_buy:
                    cash = -led.cash_usd() * frac
                    led.apply_fill(_fill("buy", 10 * frac, cash), mark_usd=1)
                elif held:
                    cash = held.qty * frac
                    led.apply_fill(_fill("sell", held.qty * frac, cash), mark_usd=1)
                else:
                    continue
                total += cash
            except LedgerError:
                pass
            assert led.cash_usd() >= 0
            assert all(p.qty > 0 for p in led.positions().values())
        assert led.cash_usd() == pytest.approx(1_000 + total)


# ---- broker -------------------------------------------------------------------------------


def _approve(d: Decision) -> Verdict:
    return Verdict(decision=d, approved=True, size_usd=d.size_usd, rejections=())


def test_broker_rejections(tmp_path: Path) -> None:
    e = Env(tmp_path)
    q = e.quoter.quote_buy(e.snap(), e.infos[POOL_V2], 100.0, 0.0)
    d = decision(Action.BUY, 100.0)
    rej = Verdict(decision=d, approved=False, size_usd=0, rejections=(RejectCode.LOW_CONFIDENCE,))
    cases = [
        (rej, q, BrokerReject.NOT_APPROVED),
        (_approve(decision(Action.BUY, 99.0)), q, BrokerReject.SIZE_MISMATCH),
        (_approve(decision(Action.SELL, 100.0)), q, BrokerReject.SIDE_MISMATCH),
    ]
    for v, qq, code in cases:
        with pytest.raises(ExecutionRejected) as ex:
            e.broker.execute(v, qq)
        assert ex.value.code is code
    e.clk.advance(RISK.max_quote_age_seconds + 0.1)
    with pytest.raises(ExecutionRejected) as ex2:
        e.broker.execute(_approve(d), q)
    assert ex2.value.code is BrokerReject.QUOTE_STALE
    assert e.ledger.cash_usd() == RISK.starting_equity_paper  # nothing moved


def test_broker_fill_updates_ledger(tmp_path: Path) -> None:
    e = Env(tmp_path)
    q = e.quoter.quote_buy(e.snap(), e.infos[POOL_V2], 100.0, 0.0)
    f = e.broker.execute(_approve(decision(Action.BUY, 100.0)), q)
    assert f.qty == q.meme_qty and f.out_credited < f.out_sim
    assert e.ledger.cash_usd() == pytest.approx(RISK.starting_equity_paper - 100.1)
    assert e.ledger.positions()[MEME].qty == pytest.approx(q.meme_qty)


# ---- trader: the full order path -------------------------------------------------------------


def test_trader_buy_then_sell(tmp_path: Path) -> None:
    e = Env(tmp_path)
    info, snap = e.infos[POOL_V2], e.snap()
    out = e.trader.handle(decision(Action.BUY, 100.0), snap, info)
    assert out.filled, out.reasons
    e.trader.mark({POOL_V2: snap})
    value = e.trader.portfolio().positions_usd[MEME]
    sell = e.trader.handle(decision(Action.SELL, value, conf=0.0, cal=False), snap, info)
    assert sell.filled, sell.reasons
    assert MEME not in e.ledger.positions()
    assert e.ledger.cash_usd() < RISK.starting_equity_paper  # round trip costs money
    assert len(e.ledger.fills()) == 2


def test_trader_refuses_unscreened_and_low_confidence(tmp_path: Path) -> None:
    e = Env(tmp_path)
    info = e.infos[POOL_V2]
    o = e.trader.handle(decision(Action.BUY, 100.0, conf=0.3), e.snap(), info)
    assert o.stage == "risk" and RejectCode.LOW_CONFIDENCE in o.reasons
    o2 = e.trader.handle(decision(Action.BUY, 100.0, cal=False), e.snap(), info)
    assert RejectCode.UNCALIBRATED_CONFIDENCE in o2.reasons
    e.safety._cache.clear()
    o3 = e.trader.handle(decision(Action.BUY, 100.0), e.snap(), info)
    assert o3.stage == "screen" and "token_not_screened" in o3.reasons
    e.safety._cache[MEME] = clean_report(e.clk, sell_tax_pct=9.0)
    o4 = e.trader.handle(decision(Action.BUY, 100.0), e.snap(), info)
    assert "sell_tax_too_high" in o4.reasons
    o5 = e.trader.handle(
        decision(Action.BUY, 100.0), e.snap(issues=(SnapshotIssue.PRICE_DEVIATION,)), info
    )
    assert o5.stage == "screen"
    assert not e.ledger.fills()
    assert len(e.ledger.events("refused_risk")) == 2


def test_trader_slippage_cap_blocks_thin_pool(tmp_path: Path) -> None:
    e = Env(tmp_path, v2_reserves=(5_000 * 10**18, 1 * 10**18))
    o = e.trader.handle(decision(Action.BUY, 100.0), e.snap(), e.infos[POOL_V2])
    assert o.stage == "risk" and RejectCode.SLIPPAGE_LIMIT in o.reasons


def test_trader_position_cap(tmp_path: Path) -> None:
    e = Env(tmp_path)
    cap = RISK.starting_equity_paper * RISK.max_position_pct / 100
    o = e.trader.handle(decision(Action.BUY, cap + 1), e.snap(), e.infos[POOL_V2])
    assert RejectCode.POSITION_LIMIT in o.reasons


def test_drawdown_halt_survives_restart_and_exits_still_work(tmp_path: Path) -> None:
    e = Env(tmp_path)
    info, snap = e.infos[POOL_V2], e.snap()
    assert e.trader.handle(decision(Action.BUY, 100.0), snap, info).filled
    # simulate a large loss elsewhere: drain cash directly, then mark
    e.ledger.conn.execute("UPDATE meta SET value='8000' WHERE key='cash_usd'")
    e.trader.mark({POOL_V2: snap})
    assert e.trader.state.drawdown_halted
    assert e.ledger.events("drawdown_halt")

    # a fresh process on the same ledger comes up halted
    t2 = PaperTrader(RISK, RiskEngine(RISK), e.quoter, e.broker, e.ledger, e.safety, e.clk)
    assert t2.state.drawdown_halted
    o = t2.handle(decision(Action.BUY, 10.0), snap, info)
    assert o.stage == "risk" and RejectCode.DRAWDOWN_HALT in o.reasons
    value = t2.portfolio().positions_usd[MEME]
    sell = t2.handle(decision(Action.SELL, value, conf=0.0, cal=False), snap, info)
    assert sell.filled, sell.reasons  # exits are allowed while halted

    # manual reset is recorded
    t2.state = reset_drawdown_halt(t2.state, t2.portfolio().equity_usd, operator="tester")
    e.ledger.save_risk_state(t2.state, e.clk.now())
    assert e.ledger.events("drawdown_reset")


def test_hold_and_missing_snapshot(tmp_path: Path) -> None:
    e = Env(tmp_path)
    hold = Decision(
        action=Action.HOLD,
        token=None,
        size_usd=0,
        confidence=0,
        calibrated=False,
        reason_code=ReasonCode.NO_SIGNAL,
    )
    assert e.trader.handle(hold, None, None).stage == "hold"
    o = e.trader.handle(decision(Action.BUY, 50.0), None, None)
    assert o.stage == "quote" and not o.filled


def test_sell_without_position(tmp_path: Path) -> None:
    e = Env(tmp_path)
    o = e.trader.handle(decision(Action.SELL, 50.0), e.snap(), e.infos[POOL_V2])
    assert o.stage == "risk" and "no_position" in o.reasons
