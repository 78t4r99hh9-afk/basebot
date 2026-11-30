"""Typed messages passed between reflex, risk layer and broker."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from basebot.constants import V4_POOL_ID_CHARS

_ADDRESS_RE = re.compile(r"0x[0-9a-f]{40}")
_POOL_ID_RE = re.compile(r"0x(?:[0-9a-f]{40}|[0-9a-f]{64})")


def normalize_address(v: str) -> str:
    s = v.lower()
    if not _ADDRESS_RE.fullmatch(s):
        raise ValueError(f"not a 0x-prefixed 20-byte hex address: {v!r}")
    return s


def normalize_pool_id(v: str) -> str:
    """A pool contract address (v2/v3) or a 32-byte Uniswap v4 PoolId."""
    s = v.lower()
    if not _POOL_ID_RE.fullmatch(s):
        raise ValueError(f"not a pool address or 32-byte v4 pool id: {v!r}")
    return s


def is_v4_pool_id(v: str) -> bool:
    return len(v) == V4_POOL_ID_CHARS


def _require_tz(v: datetime) -> datetime:
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return v


Address = Annotated[str, AfterValidator(normalize_address)]
PoolId = Annotated[str, AfterValidator(normalize_pool_id)]
AwareDatetime = Annotated[datetime, AfterValidator(_require_tz)]
NonNegUsd = Annotated[float, Field(ge=0, allow_inf_nan=False)]
PosUsd = Annotated[float, Field(gt=0, allow_inf_nan=False)]

_FROZEN = ConfigDict(frozen=True, extra="forbid", strict=True)


class Action(StrEnum):
    HOLD = "hold"
    BUY = "buy"
    SELL = "sell"


class ReasonCode(StrEnum):
    """Why the reflex proposed a decision. Extended as strategies are added."""

    NO_SIGNAL = "no_signal"
    MOMENTUM_ENTRY = "momentum_entry"
    MEAN_REVERSION_ENTRY = "mean_reversion_entry"
    TAKE_PROFIT = "take_profit"
    STOP_LOSS = "stop_loss"
    TRAILING_STOP = "trailing_stop"
    TIME_STOP = "time_stop"
    REGIME_EXIT = "regime_exit"
    RISK_EXIT = "risk_exit"


class Decision(BaseModel):
    """What the reflex proposes. The risk layer decides whether it happens."""

    model_config = _FROZEN

    action: Action
    token: Address | None
    size_usd: NonNegUsd
    confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    calibrated: bool
    reason_code: ReasonCode

    @model_validator(mode="after")
    def _shape(self) -> Decision:
        if self.action is Action.HOLD:
            if self.size_usd != 0:
                raise ValueError("HOLD must have size_usd == 0")
        elif self.token is None:
            raise ValueError(f"{self.action} requires a token")
        return self


class MarketQuote(BaseModel):
    """Pre-trade estimate for one order on one pool."""

    model_config = _FROZEN

    token: Address
    pool_liquidity_usd: PosUsd
    est_slippage_bps: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    observed_at: AwareDatetime


class Portfolio(BaseModel):
    """Marked-to-market view of the paper account."""

    model_config = _FROZEN

    equity_usd: Annotated[float, Field(allow_inf_nan=False)]
    positions_usd: dict[Address, PosUsd]

    @property
    def exposure_usd(self) -> float:
        return sum(self.positions_usd.values())


class RiskState(BaseModel):
    """Persistent halt bookkeeping. Updated only by RiskEngine.mark()."""

    model_config = _FROZEN

    peak_equity_usd: PosUsd
    day: date
    day_start_equity_usd: PosUsd
    drawdown_halted: bool
    drawdown_halted_at: AwareDatetime | None = None
    drawdown_reset_by: str | None = None


class RejectCode(StrEnum):
    BAD_TIMESTAMP = "bad_timestamp"
    STATE_NOT_CURRENT = "state_not_current"
    NON_POSITIVE_EQUITY = "non_positive_equity"
    DRAWDOWN_HALT = "drawdown_halt"
    DAILY_LOSS_HALT = "daily_loss_halt"
    ZERO_SIZE = "zero_size"
    QUOTE_MISSING = "quote_missing"
    QUOTE_TOKEN_MISMATCH = "quote_token_mismatch"
    QUOTE_STALE = "quote_stale"
    QUOTE_FROM_FUTURE = "quote_from_future"
    UNCALIBRATED_CONFIDENCE = "uncalibrated_confidence"
    LOW_CONFIDENCE = "low_confidence"
    POSITION_LIMIT = "position_limit"
    EXPOSURE_LIMIT = "exposure_limit"
    MAX_OPEN_POSITIONS = "max_open_positions"
    POOL_SIZE_LIMIT = "pool_size_limit"
    SLIPPAGE_LIMIT = "slippage_limit"
    NO_POSITION = "no_position"
    SELL_EXCEEDS_POSITION = "sell_exceeds_position"


class Verdict(BaseModel):
    """The risk layer's ruling. Only an approved verdict may reach a broker."""

    model_config = _FROZEN

    decision: Decision
    approved: bool
    size_usd: NonNegUsd
    rejections: tuple[RejectCode, ...]

    @model_validator(mode="after")
    def _shape(self) -> Verdict:
        if self.approved and self.rejections:
            raise ValueError("approved verdict cannot carry rejections")
        if not self.approved and (not self.rejections or self.size_usd != 0):
            raise ValueError("rejected verdict needs reasons and size_usd == 0")
        return self
