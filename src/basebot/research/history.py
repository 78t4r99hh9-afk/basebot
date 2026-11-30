"""Historical bars for the research universe, cached on disk."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from basebot.clock import Clock
from basebot.config import DataConfig, ExecutionConfig, RiskConfig, StrategyConfig
from basebot.constants import BPS_PER_UNIT, DECIMAL_BASE
from basebot.data.http import SourceError
from basebot.data.models import PoolInfo, PoolKind
from basebot.data.snapshot import PoolSnapshot
from basebot.data.wiring import DataStack
from basebot.reflex.bars import Bar, normalize, step_seconds
from basebot.universe import select_tradable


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
    measured_roundtrip_bps: float | None = None  # v4: on-chain buy+sell simulation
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


def _measure_v4_roundtrip(
    stack: DataStack, info: PoolInfo, s: PoolSnapshot, size_usd: float
) -> float | None:
    """Buy `size_usd` of the meme token and sell it straight back, both simulated by the
    on-chain V4Quoter. Returns the round-trip loss in bps (fees, hooks, impact), or
    None for non-v4 pools or when the simulation fails."""
    if info.kind is not PoolKind.V4 or not s.price_usd or not s.price_native_dex:
        return None
    quote_usd = s.price_usd / s.price_native_dex
    zfo = s.quote_token == info.token0
    dec_in = info.decimals0 if zfo else info.decimals1
    raw_in = int(size_usd / quote_usd * DECIMAL_BASE**dec_in)
    try:
        out = stack.rpc.quote_v4(info, zfo, raw_in, block=True)
        back = stack.rpc.quote_v4(info, not zfo, out, block=True) if out else 0
    except SourceError:
        return None
    return (1 - back / raw_in) * BPS_PER_UNIT if raw_in else None


def fetch_histories(
    stack: DataStack,
    risk: RiskConfig,
    data: DataConfig,
    ex: ExecutionConfig,
    strat: StrategyConfig,
    clock: Clock,
    log: Callable[[str], None] = print,
) -> list[PoolHistory]:
    """Tradable pools only (see basebot.universe)."""
    sel = select_tradable(stack, risk, data, ex, strat.research.top_pool_pages)
    log(f"universe: {sel.discovered} pools with an allowed quote token")
    log(f"tradable (validated factory, known fee): {sel.on_validated_factory}")
    log(f"after screens and one-pool-per-token: {len(sel.tradable)}")
    out: list[PoolHistory] = []
    tf = strat.bars.timeframe_minutes
    cached = {h.pool: h for h in load_all(Path(strat.research.history_dir))}
    for t in sel.tradable:
        p, s, info = t.pool, t.snapshot, t.info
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
            measured_roundtrip_bps=_measure_v4_roundtrip(stack, info, s, strat.backtest.size_usd),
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
