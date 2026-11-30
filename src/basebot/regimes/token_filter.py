"""Token filter (config.yaml section 4): plain code, fail closed, every reason logged.

Holder concentration: free sources give only the CURRENT top-10 holders (no 24h history),
so every result is labelled "current-only" as the owner's locked rule requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from basebot.config import SafetyFlag
from basebot.constants import HOURS_PER_DAY, SECONDS_PER_HOUR
from basebot.data.models import SafetyReport
from basebot.data.snapshot import PoolSnapshot

HOLDER_METHOD = "current-only"
DAY_SECONDS = HOURS_PER_DAY * SECONDS_PER_HOUR


@dataclass(frozen=True)
class FilterConfig:
    min_liquidity_usd: float
    min_age_days: float
    max_buy_tax_pct: float
    max_sell_tax_pct: float
    max_top10_pct: float
    forbidden: frozenset[SafetyFlag]
    quotes: frozenset[str]
    excluded: frozenset[str]

    @classmethod
    def load(
        cls, path: str | Path = "config.yaml", risk_excluded: frozenset[str] = frozenset()
    ) -> FilterConfig:
        tf = yaml.safe_load(Path(path).read_text())["token_filter"]
        return cls(
            min_liquidity_usd=float(tf["min_pool_liquidity_usd"]),
            min_age_days=float(tf["min_token_age_days"]),
            max_buy_tax_pct=float(tf["max_buy_tax_pct"]),
            max_sell_tax_pct=float(tf["max_sell_tax_pct"]),
            max_top10_pct=float(tf["holder_concentration"]["max_top10_holders_pct"]),
            forbidden=frozenset(SafetyFlag(f) for f in tf["forbidden_contract_flags"]),
            quotes=frozenset(a.lower() for a in tf["allowed_quote_tokens"]),
            excluded=risk_excluded,  # stablecoins, wrapped majors, LSTs (config/risk.yaml list)
        )


@dataclass(frozen=True)
class FilterResult:
    passed: bool
    reasons: tuple[str, ...]
    holder_method: str = HOLDER_METHOD


def check_token(
    snap: PoolSnapshot, rep: SafetyReport | None, cfg: FilterConfig, now: datetime
) -> FilterResult:
    r: list[str] = []
    if snap.token is None or snap.quote_token is None:
        r.append("pool tokens unknown")
    else:
        if snap.quote_token.lower() not in cfg.quotes:
            r.append("not paired with WETH or USDC")
        if snap.token.lower() in cfg.excluded:
            r.append("stablecoin / wrapped major / staking token")
    liq = snap.liquidity_usd
    if liq is None:
        r.append("liquidity unknown")
    elif liq < cfg.min_liquidity_usd:
        r.append(f"liquidity ${liq:,.0f} < ${cfg.min_liquidity_usd:,.0f}")
    if snap.created_at is None:
        r.append("age unknown")
    elif (age := (now - snap.created_at).total_seconds() / DAY_SECONDS) < cfg.min_age_days:
        r.append(f"age {age:.1f} days < {cfg.min_age_days:g}")
    if rep is None:
        r.append("no safety report (honeypot / contract checks unavailable)")
        return FilterResult(False, tuple(r))
    r += [f"contract: {f.value}" for f in sorted(rep.flags & cfg.forbidden)]
    r += [f"contract: {f.value} could not be checked" for f in sorted(rep.unknown & cfg.forbidden)]
    for name, v, cap in (
        ("buy tax", rep.buy_tax_pct, cfg.max_buy_tax_pct),
        ("sell tax", rep.sell_tax_pct, cfg.max_sell_tax_pct),
        (f"top-10 holders ({HOLDER_METHOD})", rep.top10_holder_pct, cfg.max_top10_pct),
    ):
        if v is None:
            r.append(f"{name} unknown")
        elif v > cap:
            r.append(f"{name} {v:.1f}% > {cap:g}%")
    return FilterResult(not r, tuple(r))
