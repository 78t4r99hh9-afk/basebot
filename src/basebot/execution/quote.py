"""Fill quotes from fresh on-chain state.

Every quote re-reads the pool (and, for concentrated liquidity, its tick data) at
quote time; the snapshot is used only for USD conversion and liquidity. Cost is
reported all-in against the pre-trade on-chain mid:

    total_cost_bps = 1 - (value received at mid - gas) / (value given at mid)

which includes LP fee, price impact, token tax, the paper haircuts and gas. This
is the figure the risk layer compares with max_slippage_bps.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from basebot.clock import Clock
from basebot.config import ExecutionConfig
from basebot.constants import BPS_PER_UNIT, DECIMAL_BASE, NULL_ADDRESS, Q96
from basebot.data.http import SourceError
from basebot.data.models import PoolInfo, PoolKind, PoolState
from basebot.data.rpc import BaseRpcClient, QuoteReverted
from basebot.data.snapshot import PoolSnapshot
from basebot.execution.amm import InsufficientLiquidity, cl_amount_out, v2_amount_out
from basebot.types import Address, AwareDatetime, MarketQuote, PoolId

_PCT = 100
Fin = Annotated[float, Field(allow_inf_nan=False)]
Pos = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class QuoteError(Exception):
    """No trustworthy quote could be produced. The order must not proceed."""


class Side(StrEnum):
    BUY = "buy"  # quote token -> meme token
    SELL = "sell"  # meme token -> quote token


class FillQuote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pool: PoolId
    token: Address
    quote_token: Address
    side: Side
    kind: PoolKind
    block: int
    observed_at: AwareDatetime

    requested_usd: Pos  # the decision's size_usd this quote was built for
    amount_in: Pos  # human units of the input token
    amount_out_sim: Pos  # AMM output after LP fee, before tax and haircuts
    amount_out: Pos  # credited by the paper fill: after tax and haircuts
    meme_qty: Pos  # meme tokens bought or sold
    mid_quote_per_meme: Pos  # pre-trade on-chain mid
    quote_usd: Pos  # USD per quote token
    input_value_usd: Pos  # at mid
    output_value_usd: Fin  # what the fill credits, at USD, before gas
    pool_liquidity_usd: Pos

    fee_bps: Fin
    impact_bps: Fin
    tax_bps: Fin
    haircut_bps: Fin
    gas_usd: Fin
    total_cost_bps: Fin
    ticks_crossed: int

    def market_quote(self) -> MarketQuote:
        return MarketQuote(
            token=self.token,
            pool_liquidity_usd=self.pool_liquidity_usd,
            est_slippage_bps=max(self.total_cost_bps, 0.0),
            observed_at=self.observed_at,
        )

    def age_seconds(self, now: datetime) -> float:
        return (now - self.observed_at).total_seconds()


class Quoter:
    def __init__(self, rpc: BaseRpcClient, cfg: ExecutionConfig, clock: Clock) -> None:
        self.rpc, self.cfg, self.clock = rpc, cfg, clock

    def check_pool(self, info: PoolInfo) -> None:
        """Refuse pools without a validated fill model, and v4 hooks the policy excludes."""
        if info.factory is None or info.factory not in self.cfg.validated_factories:
            raise QuoteError(f"pool factory {info.factory} has no validated fill model")
        if info.kind is PoolKind.V4:
            hooked = info.hooks is not None and info.hooks != NULL_ADDRESS
            v4 = self.cfg.v4
            if hooked and not v4.allow_hooked and info.hooks not in v4.allowed_hooks:
                raise QuoteError(f"v4 hooks {info.hooks} not allowed by execution.yaml v4 policy")

    def fee_bps(self, info: PoolInfo, st: PoolState | None = None) -> float:
        self.check_pool(info)
        if info.fee_bps is not None:
            return info.fee_bps
        if info.kind is PoolKind.V4 and st is not None and st.lp_fee_bps is not None:
            return st.lp_fee_bps  # dynamic fee: current value, for reporting
        raise QuoteError(f"unknown fee for pool {info.pool}")

    def quote_buy(
        self, snap: PoolSnapshot, info: PoolInfo, size_usd: float, tax_pct: float
    ) -> FillQuote:
        quote_usd = self._quote_usd(snap)
        return self._quote(snap, info, Side.BUY, size_usd / quote_usd, tax_pct, quote_usd, size_usd)

    def quote_sell(
        self, snap: PoolSnapshot, info: PoolInfo, qty: float, tax_pct: float, size_usd: float
    ) -> FillQuote:
        """`qty` meme tokens to sell; `size_usd` is the decision's requested notional."""
        return self._quote(snap, info, Side.SELL, qty, tax_pct, self._quote_usd(snap), size_usd)

    # ---- internals --------------------------------------------------------------------

    @staticmethod
    def _quote_usd(snap: PoolSnapshot) -> float:
        if not snap.price_usd or not snap.price_native_dex:
            raise QuoteError("snapshot lacks USD pricing")
        return snap.price_usd / snap.price_native_dex

    def _quote_v4(self, info: PoolInfo, side: Side, zero_for_one: bool, raw_in: int) -> float:
        """v4 fill = Uniswap's on-chain V4Quoter (exact, hooks and dynamic fees included).
        A buy also requires that selling what it would receive simulates successfully:
        hooks can block sells, and a position that cannot be exited must never open."""
        try:
            out = self.rpc.quote_v4(info, zero_for_one, raw_in)
            if out <= 0:
                raise QuoteError("v4 quote returned zero output")
            if side is Side.BUY:
                back = self.rpc.quote_v4(info, not zero_for_one, out)
                if back <= 0:
                    raise QuoteError("v4 sell-back simulation returned zero")
        except QuoteReverted as e:
            what = "sell-back simulation" if side is Side.BUY else "quote"
            raise QuoteError(f"v4 {what} failed: {e}") from e
        except SourceError as e:
            raise QuoteError(f"v4 quoter unavailable: {e}") from e
        return float(out)

    def _fresh_state(self, info: PoolInfo) -> PoolState:
        try:
            st = self.rpc.read_states([info]).get(info.pool)
        except SourceError as e:
            raise QuoteError(f"pool state unavailable: {e}") from e
        if st is None:
            raise QuoteError("pool state unavailable")
        return st

    def _quote(
        self,
        snap: PoolSnapshot,
        info: PoolInfo,
        side: Side,
        amount_in: float,
        tax_pct: float,
        quote_usd: float,
        requested_usd: float,
    ) -> FillQuote:
        if amount_in <= 0 or requested_usd <= 0:
            raise QuoteError("amount must be positive")
        if snap.token is None or snap.quote_token is None or snap.liquidity_usd is None:
            raise QuoteError("snapshot incomplete")
        if info.pool != snap.pool or {snap.token, snap.quote_token} != {info.token0, info.token1}:
            raise QuoteError("snapshot does not match pool")
        if not 0 <= tax_pct < _PCT:
            raise QuoteError(f"bad tax {tax_pct}")
        meme, quote = snap.token, snap.quote_token
        self.check_pool(info)
        st = self._fresh_state(info)
        mid = st.price_of(meme)  # quote per meme
        if not mid:
            raise QuoteError("no on-chain mid price")
        token_in = quote if side is Side.BUY else meme
        zero_for_one = token_in == info.token0
        dec_in = info.decimals0 if zero_for_one else info.decimals1
        dec_out = info.decimals1 if zero_for_one else info.decimals0
        raw_in = amount_in * DECIMAL_BASE**dec_in
        fee = self.fee_bps(info, st)

        crossed = 0
        try:
            if info.kind is PoolKind.V2_VOLATILE:
                if st.reserve0 is None or st.reserve1 is None:
                    raise QuoteError("no reserves")
                r_in, r_out = (
                    (st.reserve0, st.reserve1) if zero_for_one else (st.reserve1, st.reserve0)
                )
                raw_out = v2_amount_out(raw_in, r_in, r_out, fee)
            elif info.kind is PoolKind.CONCENTRATED:
                if st.sqrt_price_x96 is None or st.liquidity is None or st.tick is None:
                    raise QuoteError("no CL state")
                try:
                    ticks = self.rpc.read_ticks(
                        info, st.tick, self.cfg.concentrated.bitmap_words_each_side
                    )
                except SourceError as e:
                    raise QuoteError(f"tick data unavailable: {e}") from e
                sw = cl_amount_out(
                    raw_in, st.sqrt_price_x96 / Q96, st.liquidity, st.tick, ticks, zero_for_one, fee
                )
                raw_out, crossed = sw.amount_out, sw.ticks_crossed
            elif info.kind is PoolKind.V4:
                raw_out = self._quote_v4(info, side, zero_for_one, int(raw_in))
            else:
                raise QuoteError(f"cannot quote {info.kind} pools")
        except InsufficientLiquidity as e:
            raise QuoteError(f"insufficient liquidity: {e}") from e

        out_sim = raw_out / DECIMAL_BASE**dec_out
        if out_sim <= 0:
            raise QuoteError("zero output")
        haircut = self.cfg.haircuts.mev_bps + self.cfg.haircuts.latency_drift_bps
        keep = (1 - tax_pct / _PCT) * (1 - haircut / BPS_PER_UNIT)
        out = out_sim * keep

        if side is Side.BUY:
            in_usd = amount_in * quote_usd
            ideal_out = amount_in / mid  # meme at mid
            out_usd = out * mid * quote_usd
            meme_qty = out
        else:
            in_usd = amount_in * mid * quote_usd
            ideal_out = amount_in * mid  # quote at mid
            out_usd = out * quote_usd
            meme_qty = amount_in
        gas = self.cfg.gas.usd_per_swap
        after_fee = ideal_out * (1 - fee / BPS_PER_UNIT)
        impact = (1 - out_sim / after_fee) * BPS_PER_UNIT
        total = (1 - (out_usd - gas) / in_usd) * BPS_PER_UNIT
        return FillQuote(
            pool=info.pool,
            token=meme,
            quote_token=quote,
            side=side,
            kind=info.kind,
            block=st.block,
            observed_at=self.clock.now(),
            requested_usd=requested_usd,
            amount_in=amount_in,
            amount_out_sim=out_sim,
            amount_out=out,
            meme_qty=meme_qty,
            mid_quote_per_meme=mid,
            quote_usd=quote_usd,
            input_value_usd=in_usd,
            output_value_usd=out_usd,
            pool_liquidity_usd=snap.liquidity_usd,
            fee_bps=fee,
            impact_bps=impact,
            tax_bps=tax_pct * _PCT,
            haircut_bps=haircut,
            gas_usd=gas,
            total_cost_bps=total,
            ticks_crossed=crossed,
        )
