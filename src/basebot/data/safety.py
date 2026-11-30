"""Token safety: merge GoPlus + Honeypot.is (worst case wins), cache, screen.

Fail closed: a source that errors, a field that is missing, or a report that is
too old all count as failures.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import timedelta

from basebot.clock import Clock
from basebot.config import SafetyFlag, ScreenConfig
from basebot.data.http import SourceError
from basebot.data.models import SafetyReport
from basebot.data.sources import SafetyPart

# Fields only GoPlus reports. Missing → unknown, which fails the screen.
_GOPLUS_ONLY = frozenset(SafetyFlag) - {SafetyFlag.SIMULATION_FAILED}


def _worst(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return max(known) if known else None


def merge(token: str, parts: list[SafetyPart], clock: Clock) -> SafetyReport:
    flags: set[SafetyFlag] = set()
    unknown: set[SafetyFlag] = set()
    for p in parts:
        flags |= p.flags
        unknown |= p.unknown
    sources = tuple(p.source for p in parts)
    if "goplus" not in sources:
        unknown |= _GOPLUS_ONLY
    if "honeypot.is" not in sources:
        flags.add(SafetyFlag.SIMULATION_FAILED)
    # A flag one source confirms as present is a flag, not an unknown.
    unknown -= flags
    return SafetyReport(
        token=token,
        checked_at=clock.now(),
        sources=sources,
        flags=frozenset(flags),
        unknown=frozenset(unknown),
        buy_tax_pct=_worst([p.buy_tax_pct for p in parts]),
        sell_tax_pct=_worst([p.sell_tax_pct for p in parts]),
        top10_holder_pct=_worst([p.top10_holder_pct for p in parts]),
        top10_contract_pct=_worst([p.top10_contract_pct for p in parts]),
        owner_pct=_worst([p.owner_pct for p in parts]),
        creator_pct=_worst([p.creator_pct for p in parts]),
        holder_count=min(
            (p.holder_count for p in parts if p.holder_count is not None), default=None
        ),
    )


class SafetyService:
    """Fetches and caches safety reports. Not in the hot path."""

    def __init__(
        self,
        fetchers: list[Callable[[str], SafetyPart]],
        clock: Clock,
        screens: ScreenConfig,
    ) -> None:
        self.fetchers, self.clock, self.screens = fetchers, clock, screens
        self._cache: dict[str, SafetyReport] = {}
        self._lock = threading.Lock()

    def cached(self, token: str) -> SafetyReport | None:
        with self._lock:
            return self._cache.get(token)

    def get(self, token: str, refresh: bool = False) -> tuple[SafetyReport, list[str]]:
        """Returns the report and any source errors (which already count against it)."""
        rep = self.cached(token)
        if rep is not None and not refresh and not self._stale(rep):
            return rep, []
        parts: list[SafetyPart] = []
        errors: list[str] = []
        for fetch in self.fetchers:
            try:
                parts.append(fetch(token))
            except SourceError as e:
                errors.append(str(e))
        rep = merge(token, parts, self.clock)
        with self._lock:
            self._cache[token] = rep
        return rep, errors

    def _stale(self, rep: SafetyReport) -> bool:
        age = self.clock.now() - rep.checked_at
        return age > timedelta(minutes=self.screens.max_safety_report_age_minutes)
