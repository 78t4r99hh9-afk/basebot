"""`python -m basebot.quote [--usd N]`: live all-in cost of a round trip on scanned pools.

Read-only. For each pool from discovery it quotes a BUY of N USD and an immediate
SELL of the tokens that buy would receive, with the full cost breakdown.
"""

from __future__ import annotations

import argparse
import sys
import time

from basebot.clock import SystemClock
from basebot.config import (
    ConfigError,
    load_data_config,
    load_execution_config,
    load_risk_config,
)
from basebot.data.http import HttpxTransport
from basebot.data.wiring import build_stack
from basebot.execution.quote import FillQuote, QuoteError, Quoter
from basebot.scan import discover


def _fmt(q: FillQuote) -> str:
    return (
        f"fee {q.fee_bps:6.1f}  impact {q.impact_bps:6.1f}  tax {q.tax_bps:5.0f}  "
        f"haircut {q.haircut_bps:4.0f}  gas ${q.gas_usd:.2f}  => all-in {q.total_cost_bps:7.1f} bps"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basebot.quote")
    ap.add_argument("--usd", type=float, default=None, help="buy size (default: position cap)")
    args = ap.parse_args(argv)
    try:
        risk = load_risk_config("config/risk.yaml")
        data = load_data_config("config/data.yaml")
        ex = load_execution_config("config/execution.yaml")
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    size = args.usd or risk.starting_equity_paper * risk.max_position_pct / 100
    clock = SystemClock()
    t = HttpxTransport(data.http)
    stack = build_stack(data, risk, t, clock, sleep=time.sleep)
    quoter = Quoter(stack.rpc, ex, clock)
    disc = discover(stack.gecko, data.discovery.pages_per_feed, risk.screens.allowed_quote_tokens)
    cands = disc.pools[: data.discovery.max_candidates]
    pools = [p.pool for p in cands]
    stack.snapshots.prepare(pools, {p.pool: p.created_at for p in cands})
    snaps = stack.snapshots.build(pools).snapshots
    print(f"round trip of ${size:,.0f}; cap is max_slippage_bps={risk.max_slippage_bps:g}\n")
    for p in pools:
        s, info = snaps[p], stack.snapshots.infos.get(p)
        head = f"{s.symbol[:10]:<11}{(s.kind or '-'):<14}"
        if info is None or not s.complete:
            print(f"{head}skip: {', '.join(s.issues) or 'not described'}")
            continue
        try:
            time.sleep(0.5)  # stay under the public RPC's rate limit
            b = quoter.quote_buy(s, info, size, 0.0)
            time.sleep(0.5)
            sl = quoter.quote_sell(s, info, b.meme_qty, 0.0, b.output_value_usd)
        except QuoteError as e:
            print(f"{head}no quote: {e}")
            continue
        ok = "ok " if b.total_cost_bps <= risk.max_slippage_bps else "CAP"
        print(f"{head}BUY  {_fmt(b)} {ok}\n{'':<25}SELL {_fmt(sl)}")
    stack.snapshots.close()
    t.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
