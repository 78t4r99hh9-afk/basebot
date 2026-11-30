"""Data feed for the regime agent.

1. Price history: 15-minute USD OHLCV bars from GeckoTerminal (built from on-chain swaps),
   paged back as far as the free API serves them, cached on disk.
2. Live price check (stale-data rule, config.yaml section 8):
     main   = the DEX pool read directly over Base RPC
     backup = DexScreener
   Main stale -> use backup. Both stale, or they disagree by more than the limit ->
   PAUSE (cancel pending orders, block entries, URGENT alert).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from basebot.data.http import SourceError
from basebot.data.snapshot import PoolSnapshot
from basebot.data.sources import GeckoTerminalClient
from basebot.reflex.bars import Bar, normalize
from basebot.regimes.config import RegimeConfig

Row = tuple[int, float, float, float, float, float]


class BarHistory:
    def __init__(
        self, gecko: GeckoTerminalClient, cache_dir: Path, log: Callable[[str], None] = print
    ):
        self.gecko, self.dir, self.log = gecko, cache_dir, log
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, pool: str) -> Path:
        return self.dir / f"{pool}.json"

    def load_rows(self, pool: str) -> list[Row]:
        p = self._path(pool)
        return [tuple(r) for r in json.loads(p.read_text())] if p.exists() else []

    def bars(self, pool: str, step: int) -> list[Bar]:
        return normalize((Bar(*r) for r in self.load_rows(pool)), step)

    def update(self, pool: str, token: str, minutes: int, max_pages: int) -> int:
        """Fetch newest pages until they overlap the cache; on a first fetch, page back
        until the source runs out (or max_pages). Returns the number of cached rows."""
        rows = {r[0]: r for r in self.load_rows(pool)}
        known = set(rows)
        first = not rows
        before: int | None = None
        for _ in range(max_pages):
            try:
                page = self.gecko.ohlcv(pool, token, minutes, before)
            except SourceError as e:
                self.log(f"  ! price history: {e}")
                break
            if not page:
                break
            new = [r for r in page if r[0] not in known]
            for r in page:
                rows[r[0]] = r  # newest copy wins (the last bar may have been forming)
            if not first and len(new) < len(page):
                break  # reached what we already have
            before = min(r[0] for r in page)
        out = sorted(rows.values())
        self._path(pool).write_text(json.dumps(out))
        return len(out)


class FeedStatus(StrEnum):
    OK = "OK"  # main source fresh, agrees with backup (or backup unavailable)
    BACKUP = "BACKUP"  # main stale, using the backup
    PAUSE = "PAUSE"  # both stale, or they disagree: block entries, urgent alert


@dataclass(frozen=True)
class PriceCheck:
    status: FeedStatus
    price_native: float | None  # meme token price in quote-token units, from the source used
    source: str | None
    main_age_s: float | None
    backup_age_s: float | None
    disagreement_pct: float | None
    reason: str


def check_prices(
    snap: PoolSnapshot,
    main_seen_at: datetime | None,
    backup_seen_at: datetime | None,
    now: datetime,
    cfg: RegimeConfig,
) -> PriceCheck:
    """Apply the stale-data rule to one pool. `*_seen_at` = when each source last
    returned a valid price for this pool (the snapshot's own prices count as now)."""
    stale_s = cfg.stale_after_bars * cfg.bar_seconds
    main_px, backup_px = snap.price_native_chain, snap.price_native_dex
    main_age = (now - main_seen_at).total_seconds() if main_seen_at else None
    backup_age = (now - backup_seen_at).total_seconds() if backup_seen_at else None
    main_ok = main_px is not None and main_age is not None and main_age <= stale_s
    backup_ok = backup_px is not None and backup_age is not None and backup_age <= stale_s
    dis = None
    if main_px and backup_px:
        dis = abs(main_px - backup_px) / main_px * 100

    def out(st: FeedStatus, px: float | None, src: str | None, why: str) -> PriceCheck:
        return PriceCheck(st, px, src, main_age, backup_age, dis, why)

    if not main_ok and not backup_ok:
        return out(FeedStatus.PAUSE, None, None, "URGENT: both price sources are stale or missing")
    if main_ok and backup_ok and dis is not None and dis > cfg.max_disagreement_pct:
        return out(
            FeedStatus.PAUSE,
            None,
            None,
            f"URGENT: sources disagree by {dis:.2f}% (limit {cfg.max_disagreement_pct:g}%)",
        )
    if main_ok:
        why = "on-chain pool fresh" + (
            f", DexScreener agrees within {dis:.2f}%"
            if dis is not None and backup_ok
            else ", DexScreener unavailable (main alone is allowed)"
        )
        return out(FeedStatus.OK, main_px, "on-chain", why)
    return out(
        FeedStatus.BACKUP, backup_px, "dexscreener", "on-chain pool stale: using DexScreener"
    )
