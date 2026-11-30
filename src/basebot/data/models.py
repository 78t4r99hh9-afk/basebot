"""Typed records produced by the data layer. All are immutable."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from basebot.config import SafetyFlag
from basebot.constants import DECIMAL_BASE, Q96
from basebot.types import Address, AwareDatetime, PoolId

_FROZEN = ConfigDict(frozen=True, extra="forbid")
NonNeg = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Window(StrEnum):
    M5 = "m5"
    H1 = "h1"
    H6 = "h6"
    H24 = "h24"


class PoolRef(BaseModel):
    """A candidate pool found by discovery (GeckoTerminal)."""

    model_config = _FROZEN

    pool: PoolId
    dex_id: str
    name: str
    base_token: Address
    quote_token: Address
    reserve_usd: NonNeg
    created_at: AwareDatetime
    feed: str


class TxnCounts(BaseModel):
    model_config = _FROZEN
    buys: Annotated[int, Field(ge=0)]
    sells: Annotated[int, Field(ge=0)]


class DexPair(BaseModel):
    """Market state for one pool from DexScreener. Missing windows are None."""

    model_config = _FROZEN

    pool: PoolId
    dex_id: str
    base_token: Address
    base_symbol: str
    quote_token: Address
    quote_symbol: str
    price_usd: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    price_native: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    liquidity_usd: NonNeg
    fdv_usd: NonNeg | None
    market_cap_usd: NonNeg | None
    created_at: AwareDatetime | None
    volume_usd: dict[Window, NonNeg]
    txns: dict[Window, TxnCounts]
    price_change_pct: dict[Window, Annotated[float, Field(allow_inf_nan=False)]]


class PoolKind(StrEnum):
    V2_VOLATILE = "v2_volatile"  # x*y=k: Uniswap v2, Aerodrome volatile
    V2_STABLE = "v2_stable"  # Aerodrome stable curve: not traded by this system
    CONCENTRATED = "concentrated"  # Uniswap v3, Aerodrome Slipstream, Pancake v3
    V4 = "v4"  # Uniswap v4 (singleton PoolManager; may have hooks). Quoted on-chain.
    UNSUPPORTED = "unsupported"


class PoolInfo(BaseModel):
    """Static on-chain facts about a pool. Cached; changes never."""

    model_config = _FROZEN

    pool: PoolId
    kind: PoolKind
    token0: Address
    token1: Address
    decimals0: Annotated[int, Field(ge=0)]
    decimals1: Annotated[int, Field(ge=0)]
    factory: Address | None = None
    fee_bps: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None  # None: unknown
    tick_spacing: Annotated[int, Field(ge=1)] | None = None  # CL and v4 pools
    hooks: Address | None = None  # v4 only; the zero address means no hooks
    dynamic_fee: bool = False  # v4 only: the hook sets the fee per swap


class PoolState(BaseModel):
    """Live on-chain pool state from one JSON-RPC batch."""

    model_config = _FROZEN

    info: PoolInfo
    block: Annotated[int, Field(ge=0)]
    reserve0: int | None = None
    reserve1: int | None = None
    sqrt_price_x96: int | None = None
    tick: int | None = None
    liquidity: int | None = None
    lp_fee_bps: float | None = None  # v4: current LP fee from slot0

    def price_token1_per_token0(self) -> float | None:
        """Mid price in human units (token1 per 1 token0), or None if not computable."""
        d0, d1 = self.info.decimals0, self.info.decimals1
        try:
            if self.info.kind is PoolKind.V2_VOLATILE:
                if not self.reserve0 or not self.reserve1:
                    return None
                p = (self.reserve1 * DECIMAL_BASE**d0) / (self.reserve0 * DECIMAL_BASE**d1)
            elif self.info.kind in (PoolKind.CONCENTRATED, PoolKind.V4):
                if not self.sqrt_price_x96 or not self.liquidity:
                    return None
                sq = self.sqrt_price_x96 * self.sqrt_price_x96
                p = (sq * DECIMAL_BASE**d0) / (Q96 * Q96 * DECIMAL_BASE**d1)
            else:
                return None
        except (OverflowError, ZeroDivisionError):
            return None
        return p if math.isfinite(p) and p > 0 else None

    def price_of(self, token: Address) -> float | None:
        """Price of `token` in units of the other pool token."""
        p = self.price_token1_per_token0()
        if p is None:
            return None
        if token == self.info.token0:
            return p
        if token == self.info.token1:
            return 1 / p
        return None


class SafetyReport(BaseModel):
    """Merged token-contract safety view. `unknown` flags count as present."""

    model_config = _FROZEN

    token: Address
    checked_at: AwareDatetime
    sources: tuple[str, ...]
    flags: frozenset[SafetyFlag]
    unknown: frozenset[SafetyFlag]
    buy_tax_pct: NonNeg | None
    sell_tax_pct: NonNeg | None
    top10_holder_pct: NonNeg | None  # wallets (non-contracts) only
    top10_contract_pct: NonNeg | None = None  # reported, not screened
    owner_pct: NonNeg | None
    creator_pct: NonNeg | None
    holder_count: Annotated[int, Field(ge=0)] | None


class TickData(BaseModel):
    """Initialized ticks around the current price for a CL pool, for swap simulation.
    Simulation must stop (fail closed) outside [covered_lo, covered_hi)."""

    model_config = _FROZEN

    pool: PoolId
    spacing: Annotated[int, Field(ge=1)]
    covered_lo: int
    covered_hi: int
    liquidity_net: tuple[tuple[int, int], ...]  # sorted (tick, liquidityNet)
