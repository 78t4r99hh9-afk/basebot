"""Hot-path snapshot: DexScreener + on-chain state fetched in parallel, merged into
a compact numeric record per pool, with measured latency.

Static pool facts (kind, tokens, decimals) must be described beforehand via
`prepare()`; `build()` never does slow or blocking work.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from basebot.clock import Clock
from basebot.config import ScreenConfig, SnapshotConfig
from basebot.constants import MS_PER_SECOND, SNAPSHOT_LEGS
from basebot.data.http import SourceError
from basebot.data.models import DexPair, PoolInfo, PoolKind, PoolState, Window
from basebot.data.rpc import BaseRpcClient
from basebot.data.sources import DexScreenerClient
from basebot.types import Address, AwareDatetime, PoolId

_PCT = 100


class SnapshotIssue(StrEnum):
    NOT_PREPARED = "not_prepared"
    UNSUPPORTED_POOL = "unsupported_pool"
    DEX_MISSING = "dex_missing"
    CHAIN_MISSING = "chain_missing"
    QUOTE_NOT_ALLOWED = "quote_not_allowed"
    TOKEN_MISMATCH = "token_mismatch"
    PRICE_DEVIATION = "price_deviation"
    OVER_BUDGET = "over_budget"


class PoolSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pool: PoolId
    token: Address | None  # the meme token (the side that is not an allowed quote)
    quote_token: Address | None
    symbol: str
    kind: PoolKind | None
    observed_at: AwareDatetime
    block: int | None
    price_usd: float | None
    price_native_dex: float | None  # token price in quote units, DexScreener
    price_native_chain: float | None  # same, from on-chain pool state
    price_deviation_pct: float | None
    liquidity_usd: float | None
    fdv_usd: float | None
    created_at: AwareDatetime | None
    volume_usd: dict[Window, float]
    price_change_pct: dict[Window, float]
    buys: dict[Window, int]
    sells: dict[Window, int]
    state: PoolState | None
    issues: tuple[SnapshotIssue, ...]

    @property
    def complete(self) -> bool:
        return not self.issues

    @property
    def txns_h1(self) -> int | None:
        if Window.H1 not in self.buys or Window.H1 not in self.sells:
            return None
        return self.buys[Window.H1] + self.sells[Window.H1]


class SnapshotBatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshots: dict[PoolId, PoolSnapshot]
    started_at: AwareDatetime
    total_ms: Annotated[float, Field(ge=0)]
    dex_ms: float | None
    chain_ms: float | None
    within_budget: bool
    errors: tuple[str, ...]


class SnapshotBuilder:
    def __init__(
        self,
        dex: DexScreenerClient,
        rpc: BaseRpcClient,
        clock: Clock,
        cfg: SnapshotConfig,
        screens: ScreenConfig,
    ) -> None:
        self.dex, self.rpc, self.clock, self.cfg, self.screens = dex, rpc, clock, cfg, screens
        self.infos: dict[str, PoolInfo] = {}
        self.created_at: dict[str, datetime] = {}
        self._pool = ThreadPoolExecutor(max_workers=SNAPSHOT_LEGS, thread_name_prefix="snapshot")

    def prepare(
        self, pools: Sequence[str], created_at: Mapping[str, datetime] | None = None
    ) -> dict[str, str]:
        """Describe pools on-chain (slow, cached). `created_at` from discovery is used
        when DexScreener lacks a creation time. Returns errors by pool."""
        self.created_at.update(created_at or {})
        try:
            infos, errors = self.rpc.describe_many(pools)
        except SourceError as e:
            return {p: str(e) for p in pools}
        self.infos.update(infos)
        return errors

    def _timed[T](self, fn: Callable[[], T]) -> tuple[T | None, float, str | None]:
        t0 = self.clock.monotonic()
        try:
            out, err = fn(), None
        except SourceError as e:
            out, err = None, f"{type(e).__name__}: {e}"
        return out, (self.clock.monotonic() - t0) * MS_PER_SECOND, err

    def build(self, pools: Sequence[str]) -> SnapshotBatch:
        started = self.clock.now()
        t0 = self.clock.monotonic()
        infos = [self.infos[p] for p in pools if p in self.infos]
        f_dex = self._pool.submit(self._timed, lambda: self.dex.pairs(list(pools)))
        f_chain = self._pool.submit(self._timed, lambda: self.rpc.read_states(infos))
        dex, dex_ms, dex_err = f_dex.result()
        chain, chain_ms, chain_err = f_chain.result()
        total_ms = (self.clock.monotonic() - t0) * MS_PER_SECOND
        within = total_ms <= self.cfg.latency_budget_ms
        observed = self.clock.now()

        snaps = {
            p: self._merge(p, (dex or {}).get(p), (chain or {}).get(p), observed, within)
            for p in pools
        }
        return SnapshotBatch(
            snapshots=snaps,
            started_at=started,
            total_ms=total_ms,
            dex_ms=dex_ms,
            chain_ms=chain_ms,
            within_budget=within,
            errors=tuple(e for e in (dex_err, chain_err) if e),
        )

    def _merge(
        self,
        pool: str,
        d: DexPair | None,
        st: PoolState | None,
        observed: datetime,
        within: bool,
    ) -> PoolSnapshot:
        issues: list[SnapshotIssue] = []
        info = self.infos.get(pool)
        if info is None:
            issues.append(SnapshotIssue.NOT_PREPARED)
        elif info.kind not in (PoolKind.V2_VOLATILE, PoolKind.CONCENTRATED, PoolKind.V4):
            issues.append(SnapshotIssue.UNSUPPORTED_POOL)
        if d is None:
            issues.append(SnapshotIssue.DEX_MISSING)
        if st is None:
            issues.append(SnapshotIssue.CHAIN_MISSING)
        if not within:
            issues.append(SnapshotIssue.OVER_BUDGET)

        token = quote = None
        px_dex = px_chain = dev = px_usd = None
        if d is not None:
            allowed = self.screens.allowed_quote_tokens
            if d.quote_token in allowed and d.base_token not in allowed:
                token, quote, px_dex = d.base_token, d.quote_token, d.price_native
                px_usd = d.price_usd
            elif d.base_token in allowed and d.quote_token not in allowed:
                token, quote, px_dex = d.quote_token, d.base_token, 1 / d.price_native
                px_usd = d.price_usd / d.price_native
            else:
                issues.append(SnapshotIssue.QUOTE_NOT_ALLOWED)
            if info is not None and {d.base_token, d.quote_token} != {info.token0, info.token1}:
                issues.append(SnapshotIssue.TOKEN_MISMATCH)
        if st is not None and token is not None:
            px_chain = st.price_of(token)
        if px_dex is not None and px_chain:
            dev = abs(px_dex - px_chain) / px_chain * _PCT
            if dev > self.screens.max_price_source_deviation_pct:
                issues.append(SnapshotIssue.PRICE_DEVIATION)
        elif d is not None and st is not None:
            issues.append(SnapshotIssue.PRICE_DEVIATION)

        sym = ""
        if d is not None:
            sym = d.base_symbol if token == d.base_token else d.quote_symbol
        return PoolSnapshot(
            pool=pool,
            token=token,
            quote_token=quote,
            symbol=sym,
            kind=info.kind if info else None,
            observed_at=observed,
            block=st.block if st else None,
            price_usd=px_usd,
            price_native_dex=px_dex,
            price_native_chain=px_chain,
            price_deviation_pct=dev,
            liquidity_usd=d.liquidity_usd if d else None,
            fdv_usd=d.fdv_usd if d else None,
            created_at=(d.created_at if d else None) or self.created_at.get(pool),
            volume_usd=dict(d.volume_usd) if d else {},
            price_change_pct=dict(d.price_change_pct) if d else {},
            buys={w: t.buys for w, t in d.txns.items()} if d else {},
            sells={w: t.sells for w, t in d.txns.items()} if d else {},
            state=st,
            issues=tuple(dict.fromkeys(issues)),
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False)
