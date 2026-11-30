"""`python -m basebot.regimes <command>` — Gate 2 tools (read-only, no orders).

fetch   find candidate pools, fetch 15-minute price history and hourly on-chain
        liquidity history (cached under var/regimes/)
show    tag every bar and print 20 tagged bars with reasons
proof   prove no tag uses future data (scramble the bar and everything after it)
live    read both live price sources now and apply the stale-data rule
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from basebot.clock import SystemClock
from basebot.config import load_data_config, load_execution_config, load_risk_config
from basebot.data.http import HttpxTransport
from basebot.data.models import PoolInfo
from basebot.data.wiring import DataStack, build_stack
from basebot.reflex.bars import Bar
from basebot.regimes.config import RegimeConfig, load_regime_config
from basebot.regimes.feed import BarHistory, check_prices
from basebot.regimes.liquidity import LiquidityHistory
from basebot.regimes.tagger import LiquiditySample, Regime, Tag, tag_series
from basebot.universe import select_tradable

VAR = Path("var/regimes")
UNIVERSE = VAR / "universe.json"


def _stack() -> tuple[DataStack, object, object, object]:
    risk = load_risk_config("config/risk.yaml")
    data = load_data_config("config/data.yaml")
    ex = load_execution_config("config/execution.yaml")
    stack = build_stack(data, risk, HttpxTransport(data.http), SystemClock(), sleep=time.sleep)
    return stack, risk, data, ex


def _filter_cfg() -> dict[str, float]:
    tf = yaml.safe_load(Path("config.yaml").read_text())["token_filter"]
    return {"liq": tf["min_pool_liquidity_usd"], "age_days": tf["min_token_age_days"]}


def cmd_fetch(args: argparse.Namespace) -> int:
    cfg = load_regime_config()
    stack, risk, data, ex = _stack()
    f = _filter_cfg()
    now = datetime.now(UTC)
    sel = select_tradable(stack, risk, data, ex, top_pages=args.top_pages)  # type: ignore[arg-type]
    print(
        f"discovered {sel.discovered} pools; {len(sel.tradable)} on validated DEXs, one per token"
    )
    chosen: list[dict[str, object]] = []
    for t in sel.tradable:
        s = t.snapshot
        age = (now - s.created_at).days if s.created_at else None
        why = None
        if (s.liquidity_usd or 0) < f["liq"]:
            why = f"liquidity ${s.liquidity_usd or 0:,.0f} < ${f['liq']:,.0f}"
        elif age is None:
            why = "pool age unknown"
        elif age < f["age_days"]:
            why = f"pool {age} days old < {f['age_days']:g}"
        print(
            f"  {s.symbol[:10]:<10} liq ${s.liquidity_usd or 0:>12,.0f}  age {age!s:>4}d  "
            + (f"skip: {why}" if why else "candidate")
        )
        if not why:
            chosen.append(
                {
                    "pool": t.pool,
                    "token": s.token,
                    "symbol": s.symbol[:12],
                    "info": t.info.model_dump(mode="json"),
                }
            )
    VAR.mkdir(parents=True, exist_ok=True)
    UNIVERSE.write_text(json.dumps(chosen, indent=1))
    if not chosen:
        print("no candidate pools right now")
        return 1
    bh = BarHistory(stack.gecko, VAR / "bars")
    oldest = int(now.timestamp())
    for c in chosen:
        n = bh.update(str(c["pool"]), str(c["token"]), cfg.bar_minutes, args.max_pages)
        rows = bh.load_rows(str(c["pool"]))
        if rows:
            oldest = min(oldest, rows[0][0] - cfg.params.liquidity_window_hours * 3600)
        days = (rows[-1][0] - rows[0][0]) / 86400 if rows else 0
        print(f"  {c['symbol']:<12} {n} price bars ({days:.1f} days)")
    lh = LiquidityHistory(stack.rpc, VAR / "liquidity")
    infos = [PoolInfo.model_validate(c["info"]) for c in chosen]
    p = cfg.params
    lh.update(
        infos,
        oldest,
        int(now.timestamp()),
        p.liquidity_sample_minutes * 60,
        p.liquidity_time_tolerance_minutes * 60,
    )
    return 0


def _load_universe() -> list[dict[str, object]]:
    if not UNIVERSE.exists():
        raise SystemExit("run `python -m basebot.regimes fetch` first")
    out: list[dict[str, object]] = json.loads(UNIVERSE.read_text())
    return out


def _series(c: dict[str, object], cfg: RegimeConfig) -> tuple[list[Bar], list[LiquiditySample]]:
    bars = BarHistory(None, VAR / "bars").bars(str(c["pool"]), cfg.bar_seconds)  # type: ignore[arg-type]
    liq = LiquidityHistory(None, VAR / "liquidity").samples(str(c["pool"]))  # type: ignore[arg-type]
    return bars, liq


def _when(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).astimezone().strftime("%m-%d %H:%M")


def _pt(ts: int) -> str:
    from zoneinfo import ZoneInfo

    return datetime.fromtimestamp(ts, ZoneInfo("America/Los_Angeles")).strftime("%b %d %H:%M PT")


def _pick(all_tags: dict[str, list[Tag]], n: int, seed: int) -> list[tuple[str, int]]:
    """n bars across all tokens: recent bars first, spread over every regime that occurred,
    and including bars where the switching rule acted."""
    rng = random.Random(seed)
    by_regime: dict[Regime, list[tuple[str, int]]] = {r: [] for r in Regime}
    switches: list[tuple[str, int]] = []
    for sym, tags in all_tags.items():
        recent = range(max(0, len(tags) - 96 * 7), len(tags))  # last 7 days
        for i in recent:
            by_regime[tags[i].regime].append((sym, i))
            if tags[i].switch.startswith(("switched", "stays")):
                switches.append((sym, i))
    picked: list[tuple[str, int]] = []
    pools = [v for r, v in by_regime.items() if v and r is not Regime.UNKNOWN] or [
        by_regime[Regime.UNKNOWN]
    ]
    per = max(1, (n - 4) // len(pools))
    for v in pools:
        picked += rng.sample(v, min(per, len(v)))
    picked += rng.sample(switches, min(len(switches), n - len(picked)))
    rest = [x for v in by_regime.values() for x in v if x not in picked]
    picked += rng.sample(rest, max(0, n - len(picked)))
    return sorted(set(picked[:n]), key=lambda x: (x[0], x[1]))


def cmd_show(args: argparse.Namespace) -> int:
    cfg = load_regime_config()
    all_tags: dict[str, list[Tag]] = {}
    VAR.mkdir(parents=True, exist_ok=True)
    print("token        bars  history  liquidity samples  regimes over all bars")
    for c in _load_universe():
        bars, liq = _series(c, cfg)
        tags = tag_series(bars, liq, cfg)
        sym = str(c["symbol"])
        all_tags[sym] = tags
        counts = {r.value: sum(t.regime == r for t in tags) for r in Regime}
        filled = sum(b.volume_usd == 0 for b in bars)
        print(
            f"{sym:<12} {len(bars):>5}  {len(bars) / 96:5.1f}d  {len(liq):>8}           "
            + ", ".join(f"{k} {v}" for k, v in counts.items() if v)
            + (f"   ({filled} empty bars filled flat)" if filled else "")
        )
        with (VAR / f"tags_{sym}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["bar_open_utc", "close_prev", "raw", "regime", "reason"])
            for i, t in enumerate(tags):
                w.writerow(
                    [
                        datetime.fromtimestamp(t.ts, UTC).isoformat(),
                        bars[i - 1].close if i else "",
                        t.raw,
                        t.regime,
                        t.reason,
                    ]
                )
    picks = _pick(all_tags, args.n, args.seed)
    print(f"\n{len(picks)} tagged bars (bar open time; tag uses only data from before it)\n")
    for k, (sym, i) in enumerate(picks, 1):
        t = all_tags[sym][i]
        print(f"{k:>2}. {sym:<10} {_pt(t.ts)}  {t.regime.value:<9}  {t.reason}")
    json.dump([[s, i] for s, i in picks], (VAR / "shown.json").open("w"))
    return 0


def _scramble(
    bars: list[Bar], liq: list[LiquiditySample], i: int, rng: random.Random
) -> tuple[list[Bar], list[LiquiditySample]]:
    """Replace bar i and every later bar, and every liquidity sample taken at or after
    bar i opened, with random junk (including impossible crashes and pumps)."""
    t0 = bars[i].ts
    fut: list[Bar] = []
    for b in bars[i:]:
        px = b.close * rng.choice([0.01, 0.1, 0.5, 2, 10, 100]) * rng.uniform(0.5, 1.5)
        hi, lo = px * rng.uniform(1, 3), px * rng.uniform(0.2, 1)
        fut.append(Bar(b.ts, px, hi, lo, px * rng.uniform(lo / px, hi / px), rng.uniform(0, 1e7)))
    fliq = [s if s.ts < t0 else replace(s, depth=s.depth * rng.uniform(0, 5)) for s in liq]
    fliq += [LiquiditySample(t0 + k * 3600, rng.uniform(0, 1e30)) for k in range(5)]
    return bars[:i] + fut, fliq


def cmd_proof(args: argparse.Namespace) -> int:
    cfg = load_regime_config()
    rng = random.Random(args.seed)
    shown = json.loads((VAR / "shown.json").read_text()) if (VAR / "shown.json").exists() else []
    checked = failed = 0
    for c in _load_universe():
        sym = str(c["symbol"])
        bars, liq = _series(c, cfg)
        if not bars:
            continue
        full = tag_series(bars, liq, cfg)
        idx = {i for s, i in shown if s == sym}
        idx |= set(rng.sample(range(len(bars)), min(args.per_token, len(bars))))
        for i in sorted(idx):
            fb, fl = _scramble(bars, liq, i, rng)
            # (a) future scrambled: the tag for bar i must not change
            a = tag_series(fb, fl, cfg)[i]
            # (b) future deleted: only bars before i, plus bar i's open time
            b = tag_series(
                [*bars[:i], replace(bars[i], open=1, high=1, low=1, close=1)],
                [s for s in liq if s.ts < bars[i].ts],
                cfg,
            )[i]
            ok = a == full[i] == b
            checked += 1
            failed += not ok
            if not ok:
                print(
                    f"  FAIL {sym} bar {i} {_pt(bars[i].ts)}: "
                    f"{full[i].regime} vs {a.regime}/{b.regime}"
                )
        print(
            f"  {sym:<12} {len(idx)} bars re-tagged with the future scrambled and deleted: "
            f"{'all identical' if not failed else 'MISMATCH'}"
        )
    print(
        f"\n{checked} bars checked, {failed} changed. "
        + (
            "PROOF HOLDS: no tag used data from its own bar or later."
            if not failed and checked
            else "PROOF FAILED."
        )
    )
    return 1 if failed or not checked else 0


def cmd_live(args: argparse.Namespace) -> int:
    cfg = load_regime_config()
    stack, *_ = _stack()
    uni = _load_universe()
    pools = [str(c["pool"]) for c in uni]
    stack.snapshots.prepare(pools)
    batch = stack.snapshots.build(pools)
    now = datetime.now(UTC)
    print(
        f"read both sources in {batch.total_ms:.0f} ms (dex {batch.dex_ms or 0:.0f}, "
        f"chain {batch.chain_ms or 0:.0f}); errors: {list(batch.errors) or 'none'}"
    )
    for c in uni:
        s = batch.snapshots[str(c["pool"])]
        main = now if s.price_native_chain else None
        back = now if s.price_native_dex else None
        pc = check_prices(s, main, back, now, cfg)
        print(
            f"  {c['symbol']:<12} block {s.block}  chain {s.price_native_chain or 0:.6g}  "
            f"dexscreener {s.price_native_dex or 0:.6g}  -> {pc.status.value}: {pc.reason}"
        )
    # demonstrate the rule's other branches on the first pool with simulated ages
    s = batch.snapshots[pools[0]]
    old = now - timedelta(seconds=cfg.stale_after_bars * cfg.bar_seconds + 1)
    print("\nrule demo on", uni[0]["symbol"], "(same prices, simulated source ages):")
    for label, m, b in (("main stale", old, now), ("both stale", old, old)):
        pc = check_prices(s, m, b, now, cfg)
        print(f"  {label:<11} -> {pc.status.value}: {pc.reason}")
    bad = s.model_copy(update={"price_native_dex": (s.price_native_chain or 1) * 1.05})
    pc = check_prices(bad, now, now, now, cfg)
    print(f"  {'5% apart':<11} -> {pc.status.value}: {pc.reason}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m basebot.regimes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--top-pages", type=int, default=5)
    f.add_argument("--max-pages", type=int, default=40, help="x 1000 bars of 15 min (~10 days)")
    s = sub.add_parser("show")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=2)
    p = sub.add_parser("proof")
    p.add_argument("--per-token", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    sub.add_parser("live")
    args = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "show": cmd_show, "proof": cmd_proof, "live": cmd_live}[args.cmd](
        args
    )


if __name__ == "__main__":
    raise SystemExit(main())
