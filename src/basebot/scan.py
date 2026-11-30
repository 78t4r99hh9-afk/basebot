"""`python -m basebot.scan`: discover Base pools, snapshot them, run all screens.

Read-only. Prints a table and latency figures. `--record PATH` saves every HTTP
response so tests can replay this exact run offline.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from basebot.clock import Clock, SystemClock
from basebot.config import (
    ConfigError,
    DataConfig,
    RiskConfig,
    load_data_config,
    load_risk_config,
)
from basebot.data.http import HttpxTransport, RecordingTransport, SourceError, Transport
from basebot.data.models import Window
from basebot.data.screens import ScreenResult, screen_pool, screen_token
from basebot.data.snapshot import PoolSnapshot, SnapshotBatch
from basebot.data.sources import Discovery, GeckoTerminalClient
from basebot.data.wiring import DataStack, build_stack


def discover(gecko: GeckoTerminalClient, pages: int, allowed: frozenset[str]) -> Discovery:
    out = Discovery()
    seen: set[str] = set()
    for feed in GeckoTerminalClient.FEEDS:
        for page in range(1, pages + 1):
            try:
                d = gecko.feed(feed, page)
            except SourceError as err:
                print(f"  ! {feed} p{page}: {err}", file=sys.stderr)
                continue
            out.skipped += d.skipped
            for p in d.pools:
                if p.pool in seen:
                    continue
                if (p.base_token in allowed) == (p.quote_token in allowed):
                    continue
                seen.add(p.pool)
                out.pools.append(p)
    out.pools.sort(key=lambda p: p.reserve_usd, reverse=True)
    return out


@dataclass
class ScanRow:
    snapshot: PoolSnapshot
    result: ScreenResult


@dataclass
class ScanReport:
    discovered: int
    skipped: int
    prepare_errors: dict[str, str]
    cold: SnapshotBatch
    warm: SnapshotBatch
    rows: list[ScanRow] = field(default_factory=list)
    feed_errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> list[ScanRow]:
        return [r for r in self.rows if r.result.passed]


def run_scan(stack: DataStack, data: DataConfig, risk: RiskConfig, clock: Clock) -> ScanReport:
    screens = risk.screens
    disc = discover(stack.gecko, data.discovery.pages_per_feed, screens.allowed_quote_tokens)
    cands = disc.pools[: data.discovery.max_candidates]
    pools = [p.pool for p in cands]
    prep_err = stack.snapshots.prepare(pools, {p.pool: p.created_at for p in cands})
    cold = stack.snapshots.build(pools)
    warm = stack.snapshots.build(pools)
    report = ScanReport(len(disc.pools), len(disc.skipped), prep_err, cold, warm)
    now = clock.now()
    for p in pools:
        snap = warm.snapshots[p]
        res = screen_pool(snap, screens, now)
        if res.passed and snap.token is not None:
            rep, errs = stack.safety.get(snap.token)
            tok = screen_token(rep, screens, now)
            res = ScreenResult.of(list(tok.reasons) + [f"source_error:{e}"[:80] for e in errs])
        report.rows.append(ScanRow(snap, res))
    return report


def print_report(r: ScanReport) -> None:
    print(
        f"discovered {r.discovered} pools with an allowed quote token "
        f"({r.skipped} skipped: non-address pool ids such as Uniswap v4, or unparseable); "
        f"scanned {len(r.rows)}"
    )
    for pool, msg in r.prepare_errors.items():
        print(f"  ! describe {pool}: {msg}", file=sys.stderr)
    for name, b in (("cold", r.cold), ("warm", r.warm)):
        print(
            f"snapshot {name}: total {b.total_ms:.0f} ms (dex {b.dex_ms or 0:.0f}, "
            f"chain {b.chain_ms or 0:.0f}) within_budget={b.within_budget} errors={list(b.errors)}"
        )
    print(f"\n{'symbol':<12}{'kind':<14}{'liq $':>12}{'vol24 $':>12}{'dev %':>7}  result")
    for row in r.rows:
        s, res = row.snapshot, row.result
        dev = f"{s.price_deviation_pct:.2f}" if s.price_deviation_pct is not None else "-"
        vol = s.volume_usd.get(Window.H24)
        print(
            f"{s.symbol[:11]:<12}{(s.kind or '-'):<14}{s.liquidity_usd or 0:>12,.0f}"
            f"{vol or 0:>12,.0f}{dev:>7}  "
            f"{'PASS' if res.passed else 'fail: ' + ', '.join(res.reasons[:4])}"
        )
    print(f"\n{len(r.passed)}/{len(r.rows)} pools pass every screen")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basebot.scan")
    ap.add_argument("--risk", default="config/risk.yaml")
    ap.add_argument("--data", default="config/data.yaml")
    ap.add_argument("--record", type=Path, help="save responses to this JSON file")
    args = ap.parse_args(argv)
    try:
        risk, data = load_risk_config(args.risk), load_data_config(args.data)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1

    clock = SystemClock()
    real = HttpxTransport(data.http)
    rec = RecordingTransport(real) if args.record else None
    transport: Transport = rec or real
    stack = build_stack(data, risk, transport, clock, sleep=time.sleep)
    try:
        print_report(run_scan(stack, data, risk, clock))
    finally:
        stack.snapshots.close()
        real.close()
    if rec and args.record:
        rec.recorded["__meta__"] = {"recorded_at": clock.now().isoformat()}
        rec.save(args.record)
        print(f"recorded {len(rec.recorded)} responses to {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
