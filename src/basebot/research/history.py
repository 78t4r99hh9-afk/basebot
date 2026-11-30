"""Historical bars for the research universe, cached on disk."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from basebot.clock import Clock
from basebot.config import DataConfig, ExecutionConfig, RiskConfig, StrategyConfig
from basebot.data.http import SourceError
from basebot.data.models import PoolKind
from basebot.data.sources import Discovery, GeckoTerminalClient
from basebot.data.wiring import DataStack
from basebot.reflex.bars import Bar, normalize, step_seconds


class PoolHistory(BaseModel):
    model_config = ConfigDict(frozen=True)

    pool: str
    token: str
    quote_token: str
    symbol: str
    factory: str | None
    kind: PoolKind
    fee_bps: float
    liquidity_usd: float
    fetched_at: datetime
    bars: list[tuple[int, float, float, float, float, float]]

    def as_bars(self, step: int) -> list[Bar]:
        return normalize((Bar(*b) for b in self.bars), step)


def save(h: PoolHistory, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{h.pool}.json"
    path.write_text(h.model_dump_json())
    return path


def load_all(directory: Path) -> list[PoolHistory]:
    if not directory.exists():
        return []
    return [
        PoolHistory.model_validate(json.loads(p.read_text()))
        for p in sorted(directory.glob("0x*.json"))
    ]


def research_universe(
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


def fetch_histories(
    stack: DataStack,
    risk: RiskConfig,
    data: DataConfig,
    ex: ExecutionConfig,
    strat: StrategyConfig,
    clock: Clock,
    log: Callable[[str], None] = print,
) -> list[PoolHistory]:
    """Tradable pools only: validated factory, supported kind, complete snapshot."""
    uni = research_universe(stack, risk, data, strat.research.top_pool_pages)
    pools = [p.pool for p in uni.pools]
    log(f"universe: {len(pools)} pools with an allowed quote token")
    infos, _ = stack.rpc.describe_many(pools)
    tradable = [
        p
        for p in pools
        if p in infos
        and infos[p].kind in (PoolKind.V2_VOLATILE, PoolKind.CONCENTRATED)
        and infos[p].factory in ex.validated_factories
        and infos[p].fee_bps is not None
    ]
    log(f"tradable (validated factory, known fee): {len(tradable)}")
    stack.snapshots.infos.update(infos)
    snaps = {}
    step = data.dexscreener.max_pairs_per_request
    for i in range(0, len(tradable), step):
        snaps.update(stack.snapshots.build(tradable[i : i + step]).snapshots)
    # One pool per token (the most liquid), screened like live: no excluded tokens,
    # no pools below the liquidity floor.
    sc = risk.screens
    best: dict[str, str] = {}
    for p in tradable:
        s = snaps.get(p)
        if s is None or s.token is None or s.quote_token is None or not s.liquidity_usd:
            continue
        if s.token in sc.excluded_tokens or s.liquidity_usd < sc.min_liquidity_usd:
            continue
        cur = best.get(s.token)
        if cur is None or (snaps[cur].liquidity_usd or 0) < s.liquidity_usd:
            best[s.token] = p
    log(f"after screens and one-pool-per-token: {len(best)}")
    out: list[PoolHistory] = []
    tf = strat.bars.timeframe_minutes
    cached = {h.pool: h for h in load_all(Path(strat.research.history_dir))}
    for p in best.values():
        s, info = snaps[p], infos[p]
        assert s.token is not None and s.quote_token is not None and s.liquidity_usd
        if p in cached and clock.now() - cached[p].fetched_at < timedelta(hours=1):
            out.append(cached[p])
            log(f"  {s.symbol:<10} cached")
            continue
        rows: list[tuple[int, float, float, float, float, float]] = []
        before: int | None = None
        try:
            for _ in range(strat.research.history_pages):
                page = stack.gecko.ohlcv(p, s.token, tf, before)
                if not page:
                    break
                rows += page
                before = min(r[0] for r in page)
        except SourceError as e:
            log(f"  ! {s.symbol}: {e}")
            continue
        h = PoolHistory(
            pool=p,
            token=s.token,
            quote_token=s.quote_token,
            symbol=s.symbol,
            factory=info.factory,
            kind=info.kind,
            fee_bps=float(info.fee_bps or 0.0),
            liquidity_usd=s.liquidity_usd,
            fetched_at=clock.now(),
            bars=rows,
        )
        n = len(h.as_bars(step_seconds(tf)))
        log(f"  {s.symbol:<10} {info.kind:<13} liq ${s.liquidity_usd:>12,.0f}  {n} bars")
        if n < strat.features.min_history_bars + strat.exits.max_hold_bars:
            log(f"    skipped: too little history ({n} bars)")
            continue
        out.append(h)
    return out
