"""The order path: decision -> screens -> fresh quote -> risk verdict -> paper fill.

The reflex (gate 4) only produces Decisions and calls `handle`. Every step that
refuses an order is logged to the ledger with the reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta

from basebot.clock import Clock
from basebot.config import RiskConfig
from basebot.data.models import PoolInfo
from basebot.data.safety import SafetyService
from basebot.data.screens import screen_pool, screen_token
from basebot.data.snapshot import PoolSnapshot
from basebot.execution.broker import ExecutionRejected, PaperBroker
from basebot.execution.ledger import FillRecord, Ledger
from basebot.execution.quote import FillQuote, QuoteError, Quoter
from basebot.risk import RiskEngine
from basebot.types import Action, Decision, Portfolio, RiskState, Verdict


@dataclass(frozen=True)
class Outcome:
    decision: Decision
    stage: str  # "hold" | "screen" | "quote" | "risk" | "broker" | "filled"
    reasons: tuple[str, ...]
    quote: FillQuote | None = None
    verdict: Verdict | None = None
    fill: FillRecord | None = None

    @property
    def filled(self) -> bool:
        return self.fill is not None


class PaperTrader:
    def __init__(
        self,
        risk_cfg: RiskConfig,
        engine: RiskEngine,
        quoter: Quoter,
        broker: PaperBroker,
        ledger: Ledger,
        safety: SafetyService,
        clock: Clock,
    ) -> None:
        self.cfg, self.engine, self.quoter, self.broker = risk_cfg, engine, quoter, broker
        self.ledger, self.safety, self.clock = ledger, safety, clock
        self.state: RiskState = ledger.load_risk_state() or engine.initial_state(clock.now())

    # ---- marking ------------------------------------------------------------------------

    def portfolio(self) -> Portfolio:
        return self.ledger.portfolio(
            self.clock.now(), timedelta(minutes=self.cfg.max_mark_age_minutes)
        )

    def mark(self, snapshots: Mapping[str, PoolSnapshot]) -> Portfolio:
        """Mark held positions from snapshots, update and persist halt state."""
        now = self.clock.now()
        held = self.ledger.positions()
        prices = {
            s.token: s.price_usd
            for s in snapshots.values()
            if s.token in held and s.pool == held[s.token].pool and s.complete and s.price_usd
        }
        self.ledger.record_marks(prices, now)
        p = self.portfolio()
        self.state = self.engine.mark(self.state, p.equity_usd, now)
        self.ledger.save_risk_state(self.state, now)
        self.ledger.record_equity(p, now)
        return p

    # ---- orders -------------------------------------------------------------------------

    def handle(self, d: Decision, snap: PoolSnapshot | None, info: PoolInfo | None) -> Outcome:
        if d.action is Action.HOLD:
            return Outcome(d, "hold", ())
        now = self.clock.now()
        if snap is None or info is None or snap.token != d.token:
            return self._refuse(d, "quote", ("no_snapshot_for_token",))

        held = self.ledger.positions().get(d.token or "")
        if d.action is Action.BUY:
            reasons = list(screen_pool(snap, self.cfg.screens, now).reasons)
            rep = self.safety.cached(d.token or "")
            if rep is None:
                reasons.append("token_not_screened")
            else:
                reasons += screen_token(rep, self.cfg.screens, now).reasons
            if reasons:
                return self._refuse(d, "screen", tuple(reasons))
            assert rep is not None and rep.buy_tax_pct is not None
            try:
                q = self.quoter.quote_buy(snap, info, d.size_usd, rep.buy_tax_pct)
            except QuoteError as e:
                return self._refuse(d, "quote", (str(e),))
        else:
            if held is None:
                return self._refuse(d, "risk", ("no_position",))
            rep = self.safety.cached(held.token)
            # Unknown sell tax on an exit: assume the worst tax the screens allow.
            tax = (
                rep.sell_tax_pct
                if rep is not None and rep.sell_tax_pct is not None
                else self.cfg.screens.max_sell_tax_pct
            )
            value = self.portfolio().positions_usd.get(held.token, 0.0)
            frac = 1.0 if value <= 0 or d.size_usd >= value else d.size_usd / value
            try:
                q = self.quoter.quote_sell(snap, info, held.qty * frac, tax, d.size_usd)
            except QuoteError as e:
                return self._refuse(d, "quote", (str(e),))

        p = self.portfolio()
        self.state = self.engine.mark(self.state, p.equity_usd, now)
        self.ledger.save_risk_state(self.state, now)
        v = self.engine.evaluate(d, p, self.state, q.market_quote(), now)
        if not v.approved:
            return self._refuse(d, "risk", tuple(v.rejections), quote=q, verdict=v)
        try:
            fill = self.broker.execute(v, q)
        except ExecutionRejected as e:
            return self._refuse(d, "broker", (str(e.code),), quote=q, verdict=v)
        return Outcome(d, "filled", (), quote=q, verdict=v, fill=fill)

    def _refuse(
        self,
        d: Decision,
        stage: str,
        reasons: tuple[str, ...],
        quote: FillQuote | None = None,
        verdict: Verdict | None = None,
    ) -> Outcome:
        self.ledger.log(
            self.clock.now(),
            f"refused_{stage}",
            {"token": d.token, "action": d.action, "size_usd": d.size_usd, "reasons": reasons},
        )
        return Outcome(d, stage, reasons, quote=quote, verdict=verdict)
