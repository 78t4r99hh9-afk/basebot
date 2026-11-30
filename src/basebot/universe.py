"""Which pools the system may trade: one function shared by research and the runner.

Tradable = discovered with an allowed quote token, on a validated factory with a
known fee and a supported pool kind, not an excluded token, above the liquidity
floor, and the most liquid pool for its token.
"""

from __future__ import annotations

from dataclasses import dataclass

from basebot.config import DataConfig, ExecutionConfig, RiskConfig
from basebot.data.http import SourceError
from basebot.data.models import PoolInfo, PoolKind
from basebot.data.snapshot import PoolSnapshot
from basebot.data.sources import Discovery, GeckoTerminalClient
from basebot.data.wiring import DataStack


@dataclass(frozen=True)
class Tradable:
    pool: str
    info: PoolInfo
    snapshot: PoolSnapshot


@dataclass
class Selection:
    discovered: int
    on_validated_factory: int
    tradable: list[Tradable]


def discover_pools(
    stack: DataStack, risk: RiskConfig, data: DataConfig, top_pages: int
) -> Discovery:
    """Discovery feeds plus top pools by volume, filtered to allowed quote tokens."""
    allowed = risk.screens.allowed_quote_tokens
    out = Discovery()
    seen: set[str] = set()
    feeds = [
        (f, p)
        for f in GeckoTerminalClient.FEEDS
        for p in range(1, data.discovery.pages_per_feed + 1)
    ]
    feeds += [(GeckoTerminalClient.TOP_POOLS, p) for p in range(1, top_pages + 1)]
    for feed, page in feeds:
        try:
            d = stack.gecko.feed(feed, page)
        except SourceError:
            continue
        out.skipped += d.skipped
        for p in d.pools:
            if p.pool in seen or (p.base_token in allowed) == (p.quote_token in allowed):
                continue
            seen.add(p.pool)
            out.pools.append(p)
    return out


def select_tradable(
    stack: DataStack,
    risk: RiskConfig,
    data: DataConfig,
    ex: ExecutionConfig,
    top_pages: int,
    limit: int | None = None,
) -> Selection:
    disc = discover_pools(stack, risk, data, top_pages)
    pools = [p.pool for p in disc.pools]
    infos, _ = stack.rpc.describe_many(pools)
    ok = [
        p
        for p in pools
        if p in infos
        and infos[p].kind in (PoolKind.V2_VOLATILE, PoolKind.CONCENTRATED, PoolKind.V4)
        and infos[p].factory in ex.validated_factories
        and (infos[p].fee_bps is not None or infos[p].kind is PoolKind.V4)
    ]
    stack.snapshots.infos.update(infos)
    stack.snapshots.created_at.update({p.pool: p.created_at for p in disc.pools})
    snaps: dict[str, PoolSnapshot] = {}
    step = data.dexscreener.max_pairs_per_request
    for i in range(0, len(ok), step):
        snaps.update(stack.snapshots.build(ok[i : i + step]).snapshots)
    sc = risk.screens
    best: dict[str, str] = {}
    for p in ok:
        s = snaps.get(p)
        if s is None or s.token is None or s.quote_token is None or not s.liquidity_usd:
            continue
        if s.token in sc.excluded_tokens or s.liquidity_usd < sc.min_liquidity_usd:
            continue
        cur = best.get(s.token)
        if cur is None or (snaps[cur].liquidity_usd or 0) < s.liquidity_usd:
            best[s.token] = p
    chosen = sorted(best.values(), key=lambda p: snaps[p].liquidity_usd or 0, reverse=True)
    if limit is not None:
        chosen = chosen[:limit]
    return Selection(
        discovered=len(pools),
        on_validated_factory=len(ok),
        tradable=[Tradable(p, infos[p], snaps[p]) for p in chosen],
    )
