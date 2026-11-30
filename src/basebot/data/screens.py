"""Pass/fail screens for pools and tokens. Thresholds come from risk.yaml `screens`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from basebot.config import ScreenConfig
from basebot.data.models import SafetyReport, Window
from basebot.data.snapshot import PoolSnapshot


@dataclass(frozen=True)
class ScreenResult:
    passed: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @classmethod
    def of(cls, reasons: list[str], warnings: list[str] | None = None) -> ScreenResult:
        return cls(passed=not reasons, reasons=tuple(reasons), warnings=tuple(warnings or ()))


def screen_token(rep: SafetyReport, s: ScreenConfig, now: datetime) -> ScreenResult:
    r: list[str] = []
    if now - rep.checked_at > timedelta(minutes=s.max_safety_report_age_minutes):
        r.append("report_stale")
    r += [f"flag:{f}" for f in sorted(rep.flags & s.forbidden_flags)]
    unknown = rep.unknown & s.forbidden_flags
    r += [f"unknown:{f}" for f in sorted(unknown & s.fail_on_unknown_flags)]
    w = [f"unknown:{f}" for f in sorted(unknown - s.fail_on_unknown_flags)]

    def cap(name: str, value: float | None, limit: float) -> None:
        if value is None:
            r.append(f"{name}_unknown")
        elif value > limit:
            r.append(f"{name}_too_high")

    cap("buy_tax", rep.buy_tax_pct, s.max_buy_tax_pct)
    cap("sell_tax", rep.sell_tax_pct, s.max_sell_tax_pct)
    cap("top10_holders", rep.top10_holder_pct, s.max_top10_holder_pct)
    cap("owner_pct", rep.owner_pct, s.max_owner_pct)
    cap("creator_pct", rep.creator_pct, s.max_creator_pct)
    if rep.holder_count is None:
        r.append("holder_count_unknown")
    elif rep.holder_count < s.min_holder_count:
        r.append("too_few_holders")
    return ScreenResult.of(r, w)


def screen_pool(snap: PoolSnapshot, s: ScreenConfig, now: datetime) -> ScreenResult:
    r: list[str] = [f"snapshot:{i}" for i in snap.issues]
    if snap.token in s.excluded_tokens:
        r.append("excluded_token")
    if snap.liquidity_usd is None or snap.liquidity_usd < s.min_liquidity_usd:
        r.append("low_liquidity")
    vol = snap.volume_usd.get(Window.H24)
    if vol is None or vol < s.min_volume_h24_usd:
        r.append("low_volume")
    tx = snap.txns_h1
    if tx is None or tx < s.min_txns_h1:
        r.append("low_txns")
    if snap.created_at is None:
        r.append("age_unknown")
    elif now - snap.created_at < timedelta(minutes=s.min_pool_age_minutes):
        r.append("too_new")
    return ScreenResult.of(r)
