"""Risk layer: the only component that can approve an order.

Pure functions over immutable inputs. All limits come from RiskConfig.

Policy:
- BUY must pass every check; any failure rejects the whole order (no clipping),
  so the slippage estimate always matches the size that would trade.
- SELL reduces risk, so it bypasses halts and the confidence floor, but still
  needs a fresh quote, an existing position and the exit slippage cap.
- HOLD is always approved with size 0.
- Every failing check is reported, not just the first.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from basebot.config import RiskConfig
from basebot.types import (
    Action,
    Decision,
    MarketQuote,
    Portfolio,
    RejectCode,
    RiskState,
    Verdict,
)

_PCT_PER_UNIT = 100


def _utc_day(now: datetime) -> date:
    return now.astimezone(UTC).date()


def _is_aware(ts: datetime) -> bool:
    return ts.tzinfo is not None and ts.utcoffset() is not None


class RiskEngine:
    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg

    # ---- limits derived from config -------------------------------------

    def position_cap_usd(self, equity: float) -> float:
        return equity * self.cfg.max_position_pct / _PCT_PER_UNIT

    def exposure_cap_usd(self, equity: float) -> float:
        return equity * self.cfg.max_total_exposure_pct / _PCT_PER_UNIT

    def pool_cap_usd(self, pool_liquidity_usd: float) -> float:
        return pool_liquidity_usd * self.cfg.max_position_vs_pool_pct / _PCT_PER_UNIT

    def drawdown_floor_usd(self, state: RiskState) -> float:
        return state.peak_equity_usd * (1 - self.cfg.max_drawdown_pct / _PCT_PER_UNIT)

    def daily_floor_usd(self, state: RiskState) -> float:
        return state.day_start_equity_usd * (1 - self.cfg.max_daily_loss_pct / _PCT_PER_UNIT)

    # ---- halt state -------------------------------------------------------

    def initial_state(self, now: datetime) -> RiskState:
        eq = self.cfg.starting_equity_paper
        return RiskState(
            peak_equity_usd=eq, day=_utc_day(now), day_start_equity_usd=eq, drawdown_halted=False
        )

    def mark(self, state: RiskState, equity: float, now: datetime) -> RiskState:
        """Update halt bookkeeping with the latest marked equity. Call before evaluate()."""
        if not _is_aware(now):
            raise ValueError("now must be timezone-aware")
        today = _utc_day(now)
        if today < state.day:
            raise ValueError("clock went backwards across a UTC day boundary")

        day, day_start = state.day, state.day_start_equity_usd
        if today > state.day and equity > 0:
            day, day_start = today, equity

        halted, halted_at = state.drawdown_halted, state.drawdown_halted_at
        if not halted and equity <= self.drawdown_floor_usd(state):
            halted, halted_at = True, now

        # Peak only rises while trading is live; a latched halt freezes it.
        peak = state.peak_equity_usd if halted else max(state.peak_equity_usd, equity)
        return RiskState(
            peak_equity_usd=peak,
            day=day,
            day_start_equity_usd=day_start,
            drawdown_halted=halted,
            drawdown_halted_at=halted_at,
            drawdown_reset_by=state.drawdown_reset_by,
        )

    def daily_halted(self, state: RiskState, equity: float) -> bool:
        return equity <= self.daily_floor_usd(state)

    # ---- order evaluation -------------------------------------------------

    def evaluate(
        self,
        decision: Decision,
        portfolio: Portfolio,
        state: RiskState,
        quote: MarketQuote | None,
        now: datetime,
    ) -> Verdict:
        if decision.action is Action.HOLD:
            return Verdict(decision=decision, approved=True, size_usd=0.0, rejections=())

        r: list[RejectCode] = []
        if not _is_aware(now):
            return self._reject(decision, [RejectCode.BAD_TIMESTAMP])
        if _utc_day(now) != state.day:
            r.append(RejectCode.STATE_NOT_CURRENT)
        if decision.size_usd <= 0:
            r.append(RejectCode.ZERO_SIZE)
        r += self._quote_checks(decision, quote, now)

        if decision.action is Action.BUY:
            r += self._buy_checks(decision, portfolio, state, quote)
        else:
            r += self._sell_checks(decision, portfolio, quote)

        if r:
            return self._reject(decision, r)
        return Verdict(decision=decision, approved=True, size_usd=decision.size_usd, rejections=())

    def _quote_checks(self, d: Decision, q: MarketQuote | None, now: datetime) -> list[RejectCode]:
        if q is None:
            return [RejectCode.QUOTE_MISSING]
        r: list[RejectCode] = []
        if q.token != d.token:
            r.append(RejectCode.QUOTE_TOKEN_MISMATCH)
        age = (now - q.observed_at).total_seconds()
        if age < 0:
            r.append(RejectCode.QUOTE_FROM_FUTURE)
        elif age > self.cfg.max_quote_age_seconds:
            r.append(RejectCode.QUOTE_STALE)
        return r

    def _buy_checks(
        self, d: Decision, p: Portfolio, s: RiskState, q: MarketQuote | None
    ) -> list[RejectCode]:
        r: list[RejectCode] = []
        eq = p.equity_usd
        if eq <= 0:
            return [RejectCode.NON_POSITIVE_EQUITY]

        if s.drawdown_halted or eq <= self.drawdown_floor_usd(s):
            r.append(RejectCode.DRAWDOWN_HALT)
        if self.daily_halted(s, eq):
            r.append(RejectCode.DAILY_LOSS_HALT)

        if not d.calibrated:
            r.append(RejectCode.UNCALIBRATED_CONFIDENCE)
        elif d.confidence < self.cfg.min_confidence:
            r.append(RejectCode.LOW_CONFIDENCE)

        if d.token is None:  # unreachable: Decision validation requires a token
            raise ValueError("BUY without token")
        existing = p.positions_usd.get(d.token, 0.0)
        if existing + d.size_usd > self.position_cap_usd(eq):
            r.append(RejectCode.POSITION_LIMIT)
        if p.exposure_usd + d.size_usd > self.exposure_cap_usd(eq):
            r.append(RejectCode.EXPOSURE_LIMIT)
        is_new = d.token not in p.positions_usd
        if is_new and len(p.positions_usd) + 1 > self.cfg.max_open_positions:
            r.append(RejectCode.MAX_OPEN_POSITIONS)

        if q is not None:
            if d.size_usd > self.pool_cap_usd(q.pool_liquidity_usd):
                r.append(RejectCode.POOL_SIZE_LIMIT)
            if q.est_slippage_bps > self.cfg.max_slippage_bps:
                r.append(RejectCode.SLIPPAGE_LIMIT)
        return r

    def _sell_checks(self, d: Decision, p: Portfolio, q: MarketQuote | None) -> list[RejectCode]:
        r: list[RejectCode] = []
        if d.token is None:  # unreachable: Decision validation requires a token
            raise ValueError("SELL without token")
        held = p.positions_usd.get(d.token)
        if held is None:
            r.append(RejectCode.NO_POSITION)
        elif d.size_usd > held:
            r.append(RejectCode.SELL_EXCEEDS_POSITION)
        if q is not None and q.est_slippage_bps > self.cfg.exit_max_slippage_bps:
            r.append(RejectCode.SLIPPAGE_LIMIT)
        return r

    @staticmethod
    def _reject(d: Decision, reasons: list[RejectCode]) -> Verdict:
        unique = tuple(dict.fromkeys(reasons))
        return Verdict(decision=d, approved=False, size_usd=0.0, rejections=unique)


def reset_drawdown_halt(state: RiskState, equity: float, operator: str) -> RiskState:
    """Manual reset: clears the latch and re-bases the peak at current equity.

    Requires a named operator so the reset is attributable in logs.
    """
    if not operator.strip():
        raise ValueError("operator name required for a manual drawdown reset")
    if equity <= 0:
        raise ValueError("cannot reset with non-positive equity")
    return RiskState(
        peak_equity_usd=equity,
        day=state.day,
        day_start_equity_usd=state.day_start_equity_usd,
        drawdown_halted=False,
        drawdown_halted_at=None,
        drawdown_reset_by=operator.strip(),
    )
