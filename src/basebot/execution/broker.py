"""Paper broker: the only code that changes the ledger in response to an order.

It accepts nothing but an approved Verdict plus the FillQuote the verdict was
based on, and re-checks that the two still agree at execution time.
"""

from __future__ import annotations

from enum import StrEnum

from basebot.clock import Clock
from basebot.config import RiskConfig
from basebot.execution.ledger import FillRecord, Ledger, LedgerError
from basebot.execution.quote import FillQuote, Side
from basebot.types import Action, Verdict


class BrokerReject(StrEnum):
    NOT_APPROVED = "not_approved"
    TOKEN_MISMATCH = "token_mismatch"
    SIDE_MISMATCH = "side_mismatch"
    SIZE_MISMATCH = "size_mismatch"
    QUOTE_STALE = "quote_stale"
    INSUFFICIENT_CASH = "insufficient_cash"
    NO_POSITION = "no_position"
    LEDGER = "ledger_error"


class ExecutionRejected(Exception):
    def __init__(self, code: BrokerReject, msg: str = "") -> None:
        super().__init__(f"{code}: {msg}" if msg else str(code))
        self.code = code


class PaperBroker:
    def __init__(self, ledger: Ledger, clock: Clock, risk: RiskConfig) -> None:
        self.ledger, self.clock, self.risk = ledger, clock, risk

    def execute(self, verdict: Verdict, quote: FillQuote) -> FillRecord:
        d = verdict.decision
        if not verdict.approved:
            raise ExecutionRejected(BrokerReject.NOT_APPROVED)
        if d.token != quote.token:
            raise ExecutionRejected(BrokerReject.TOKEN_MISMATCH)
        want = Side.BUY if d.action is Action.BUY else Side.SELL
        if d.action not in (Action.BUY, Action.SELL) or quote.side is not want:
            raise ExecutionRejected(BrokerReject.SIDE_MISMATCH)
        now = self.clock.now()
        age = quote.age_seconds(now)
        if age < 0 or age > self.risk.max_quote_age_seconds:
            raise ExecutionRejected(BrokerReject.QUOTE_STALE, f"{age:.2f}s")

        if quote.requested_usd != verdict.size_usd:
            raise ExecutionRejected(BrokerReject.SIZE_MISMATCH)
        if quote.side is Side.BUY:
            cash_delta = -(quote.requested_usd + quote.gas_usd)
            if self.ledger.cash_usd() + cash_delta < 0:
                raise ExecutionRejected(BrokerReject.INSUFFICIENT_CASH)
            notional = quote.requested_usd
        else:
            pos = self.ledger.positions().get(quote.token)
            if pos is None or quote.meme_qty > pos.qty:
                raise ExecutionRejected(BrokerReject.NO_POSITION)
            cash_delta = quote.output_value_usd - quote.gas_usd
            notional = quote.input_value_usd

        fill = FillRecord(
            ts=now,
            token=quote.token,
            pool=quote.pool,
            side=quote.side.value,
            qty=quote.meme_qty,
            cash_delta_usd=cash_delta,
            notional_usd=notional,
            realized_pnl_usd=None,
            gas_usd=quote.gas_usd,
            fee_bps=quote.fee_bps,
            impact_bps=quote.impact_bps,
            tax_bps=quote.tax_bps,
            haircut_bps=quote.haircut_bps,
            total_cost_bps=quote.total_cost_bps,
            out_sim=quote.amount_out_sim,
            out_credited=quote.amount_out,
            block=quote.block,
            reason_code=d.reason_code.value,
            confidence=d.confidence,
        )
        mark = quote.mid_quote_per_meme * quote.quote_usd
        try:
            self.ledger.apply_fill(fill, mark_usd=mark)
        except LedgerError as e:
            raise ExecutionRejected(BrokerReject.LEDGER, str(e)) from e
        return fill
