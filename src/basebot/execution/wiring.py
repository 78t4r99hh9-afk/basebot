"""Builds the paper order path on top of a DataStack."""

from __future__ import annotations

from basebot.clock import Clock
from basebot.config import ExecutionConfig, RiskConfig
from basebot.data.wiring import DataStack
from basebot.execution.broker import PaperBroker
from basebot.execution.ledger import Ledger
from basebot.execution.quote import Quoter
from basebot.execution.trader import PaperTrader
from basebot.risk import RiskEngine


def build_trader(
    stack: DataStack, risk: RiskConfig, ex: ExecutionConfig, ledger: Ledger, clock: Clock
) -> PaperTrader:
    quoter = Quoter(stack.rpc, ex, clock)
    broker = PaperBroker(ledger, clock, risk)
    return PaperTrader(risk, RiskEngine(risk), quoter, broker, ledger, stack.safety, clock)
