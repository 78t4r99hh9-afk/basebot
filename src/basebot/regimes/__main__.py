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
from basebot.regimes.backtest import Costs, Result, TokenData, buy_and_hold
from basebot.regimes.brake import BrakeConfig
from basebot.regimes.config import RegimeConfig, load_regime_config
from basebot.regimes.feed import BarHistory, check_prices
from basebot.regimes.liquidity import LiquidityHistory
from basebot.regimes.strategies import Params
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


def cmd_filter(args: argparse.Namespace) -> int:
    from basebot.regimes.token_filter import FilterConfig, check_token

    stack, risk, *_ = _stack()
    fc = FilterConfig.load(risk_excluded=frozenset(risk.screens.excluded_tokens))  # type: ignore[attr-defined]
    uni = _load_universe()
    pools = [str(c["pool"]) for c in uni]
    stack.snapshots.prepare(pools)
    batch = stack.snapshots.build(pools)
    now = datetime.now(UTC)
    out = {}
    for c in uni:
        s = batch.snapshots[str(c["pool"])]
        rep, errs = stack.safety.get(str(c["token"]), refresh=True)
        res = check_token(s, rep, fc, now)
        top10 = f"{rep.top10_holder_pct:.1f}%" if rep.top10_holder_pct is not None else "n/a"
        print(
            f"  {c['symbol']:<10} {'PASS' if res.passed else 'SKIP'}  top-10 {top10} "
            f"({res.holder_method})  "
            + ("; ".join(res.reasons) or "all checks passed")
            + (f"  [source errors: {errs}]" if errs else "")
        )
        out[str(c["pool"])] = {
            "passed": res.passed,
            "reasons": list(res.reasons),
            "liquidity_usd": s.liquidity_usd,
            "checked_at": now.isoformat(),
            "holder_method": res.holder_method,
        }
    (VAR / "filter.json").write_text(json.dumps(out, indent=1))
    return 0


def _token_data(cfg: RegimeConfig) -> list[TokenData]:
    filt = json.loads((VAR / "filter.json").read_text())
    out = []
    for c in _load_universe():
        f = filt.get(str(c["pool"]))
        if f is None:
            raise SystemExit("run `python -m basebot.regimes filter` first")
        bars, liq = _series(c, cfg)
        info = PoolInfo.model_validate(c["info"])
        out.append(
            TokenData(
                str(c["symbol"]),
                bars,
                tag_series(bars, liq, cfg),
                float(info.fee_bps or 0),
                float(f["liquidity_usd"] or 0),
                liq,
                bool(f["passed"]),
            )
        )
    return out


def _stats(r: Result) -> tuple[int, float, float, float]:
    wins = [t for t in r.trades if t.pnl_usd > 0]
    gain = sum(t.pnl_usd for t in wins)
    loss = -sum(t.pnl_usd for t in r.trades if t.pnl_usd <= 0)
    wr = len(wins) / len(r.trades) * 100 if r.trades else 0.0
    pf = gain / loss if loss else float("inf") if gain else 0.0
    return len(r.trades), wr, pf, sum(t.cost_usd for t in r.trades)


def cmd_backtest(args: argparse.Namespace) -> int:
    from basebot.regimes.walkforward import WFConfig, lock_holdout, walk_forward

    cfg = load_regime_config()
    ex = load_execution_config("config/execution.yaml")
    costs = Costs(
        ex.haircuts.mev_bps + ex.haircuts.latency_drift_bps, ex.gas.usd_per_swap, args.cost_mult
    )
    brake = BrakeConfig.load()
    base = Params.load()
    wf = WFConfig.load()
    equity = float(
        yaml.safe_load(Path("config.yaml").read_text())["money"]["paper_starting_capital_usd"]
    )
    data = _token_data(cfg)
    hold = lock_holdout(data, wf, VAR / "holdout.json")
    span_days = (hold.end - min(t.bars[0].ts for t in data)) / 86400
    print(
        "tokens: "
        + ", ".join(
            t.symbol + ("" if t.passes_filter else " (fails filter: skipped)") for t in data
        )
    )
    print(f"history {span_days:.0f} days -> SHORT HISTORY (under 1 year)")
    print(f"holdout LOCKED, not used here: {_pt(hold.start)} .. {_pt(hold.end)}")
    data = [t for t in data if t.passes_filter]  # failing tokens are never candidates
    folds = walk_forward(data, base, wf, costs, brake, hold, equity)
    print(
        f"\nwalk-forward: {len(folds)} folds (tune {wf.train_days}d -> test {wf.test_days}d), "
        f"costs x{args.cost_mult:g}\n"
    )
    print(
        "fold  test window     tuned b/t/z   strategies on   trades    agent  buy&hold  agent maxDD"
    )
    trades = []
    bh_eq = equity
    for k, f in enumerate(folds, 1):
        r = f.test_result
        n, wr, pf, c = _stats(r)
        bh_ret = (f.bh_end / f.bh_start - 1) * 100
        bh_eq *= f.bh_end / f.bh_start
        trades += r.trades
        on = ",".join(sorted(f.enabled)) or "none (all lost)"
        tuned = f"{f.params.breakout_bars}/{f.params.trail_atr:g}/{f.params.zone_pct:g}"
        print(
            f"{k:>4}  {_pt(f.test[0])[:6]}-{_pt(f.test[1])[:6]}  {tuned:<12}  {on:<14}  "
            f"{n:>6}  {r.net_pct:+7.2f}%  {bh_ret:+7.2f}%  {r.max_dd_pct:9.2f}%"
        )
    end_eq = folds[-1].test_result.end_equity if folds else equity
    all_r = Result(
        trades, [pt for f in folds for pt in f.test_result.curve], [], {}, equity, end_eq, equity
    )
    n, wr, pf, c = _stats(all_r)
    bh_cont = (
        buy_and_hold(data, costs, folds[0].test[0], folds[-1].test[1], equity) if folds else equity
    )
    print("\n== walk-forward result vs buy-and-hold (all unseen test weeks, after costs) ==")
    print(f"{'':<34}{'agent':>12}{'buy&hold':>12}")
    print(
        f"{'net result':<34}{(end_eq / equity - 1) * 100:>+11.2f}%"
        f"{(bh_cont / equity - 1) * 100:>+11.2f}%"
    )
    print(
        f"{'end equity (from $' + format(equity, ',.0f') + ')':<34}"
        f"{end_eq:>12,.2f}{bh_cont:>12,.2f}"
    )
    print(f"{'max drawdown':<34}{all_r.max_dd_pct:>11.2f}%{'':>12}")
    print(f"{'trades / win rate':<34}{n:>6} / {wr:4.1f}%")
    print(f"{'profit factor':<34}{pf:>12.2f}")
    print(f"{'costs paid':<34}{c:>12,.2f}")
    by: dict[str, list[float]] = {}
    for t in trades:
        by.setdefault(t.strategy, []).append(t.pnl_usd)
    for k2, v in sorted(by.items()):
        print(
            f"  {k2:<10} {len(v):>4} trades  net ${sum(v):+8.2f}  avg ${sum(v) / len(v):+.2f}  "
            f"win {sum(x > 0 for x in v) / len(v) * 100:.0f}%"
        )
    blocked: dict[str, int] = {}
    alerts = []
    for f in folds:
        for k2, v2 in f.test_result.blocked.items():
            blocked[k2] = blocked.get(k2, 0) + v2
        alerts += f.test_result.alerts
    print(
        "brake blocked entries: "
        + (", ".join(f"{k2} x{v2}" for k2, v2 in blocked.items()) or "none")
    )
    print("brake alerts: " + ("; ".join(alerts) or "none"))
    (VAR / f"trades_x{args.cost_mult:g}.csv").write_text(
        "sym,strategy,regime,entry_utc,exit_utc,entry_px,exit_px,size_usd,cost_usd,pnl_usd,why_in,why_out\n"
        + "".join(
            f"{t.sym},{t.strategy},{t.regime},"
            f"{datetime.fromtimestamp(t.entry_ts, UTC).isoformat()},"
            f"{datetime.fromtimestamp(t.exit_ts, UTC).isoformat()},"
            f"{t.entry_px:.8g},{t.exit_px:.8g},"
            f"{t.size_usd:.2f},{t.cost_usd:.4f},{t.pnl_usd:.4f},{t.why_in},{t.why_out}\n"
            for t in trades
        )
    )
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    from basebot.regimes.experiment import run_slow_trend
    from basebot.regimes.strategies.slow_trend import SlowConfig
    from basebot.regimes.walkforward import WFConfig, lock_holdout

    cfg = load_regime_config()
    ex = load_execution_config("config/execution.yaml")
    brake, base, wf, sc = BrakeConfig.load(), Params.load(), WFConfig.load(), SlowConfig.load()
    equity = float(
        yaml.safe_load(Path("config.yaml").read_text())["money"]["paper_starting_capital_usd"]
    )
    data = [t for t in _token_data(cfg) if t.passes_filter]
    hold = lock_holdout(data, wf, VAR / "holdout.json")
    print("experiment: slow_trend (pre-registered: research/plans/2026-11-30-slow-trend.yaml)")
    print(
        f"tokens: {', '.join(t.symbol for t in data)}; development data only; "
        f"holdout {_pt(hold.start)} .. {_pt(hold.end)} stays LOCKED; SHORT HISTORY"
    )
    verdict: dict[str, bool] = {}
    for mult in (1.0, 2.0):
        costs = Costs(
            ex.haircuts.mev_bps + ex.haircuts.latency_drift_bps, ex.gas.usd_per_swap, mult
        )
        folds = run_slow_trend(data, base, wf, sc, costs, brake, hold, equity, cfg.bar_minutes)
        trades = [t for f in folds for t in f.result.trades]
        end = folds[-1].result.end_equity if folds else equity
        bh = equity
        for f in folds:
            bh *= f.bh_ratio
        curve = [pt for f in folds for pt in f.result.curve]
        dd = Result(trades, curve, [], {}, equity, end, equity).max_dd_pct
        net, bh_net = (end / equity - 1) * 100, (bh / equity - 1) * 100
        print(f"\n== costs x{mult:g} ==")
        print("fold  test window     avg days  on   trades    agent  buy&hold")
        for k, f in enumerate(folds, 1):
            print(
                f"{k:>4}  {_pt(f.test[0])[:6]}-{_pt(f.test[1])[:6]}  {f.avg_days:>8}  "
                f"{'yes' if f.on else 'no ':<3}  {len(f.result.trades):>6}  "
                f"{f.result.net_pct:+7.2f}%  {(f.bh_ratio - 1) * 100:+7.2f}%"
            )
        wins = sum(t.pnl_usd > 0 for t in trades)
        print(
            f"total: agent {net:+.2f}% vs buy&hold {bh_net:+.2f}%  |  trades {len(trades)}"
            f" (win {wins / len(trades) * 100 if trades else 0:.0f}%)  |  max drawdown "
            f"{dd:.2f}%  |  costs ${sum(t.cost_usd for t in trades):.2f}"
        )
        if mult == 1.0:
            verdict["profitable after costs"] = net > 0
            verdict["beats buy-and-hold"] = net > bh_net
            verdict["max drawdown < 15%"] = dd < brake.max_drawdown_pct
            verdict[f"at least {sc.min_trades} trades"] = len(trades) >= sc.min_trades
        else:
            verdict["still profitable with costs doubled"] = net > 0
    print("\n== pre-registered pass criteria ==")
    for name, passed in verdict.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    ok = all(verdict.values())
    print("\nRESULT: " + ("PASSED all criteria" if ok else "FAILED (a failed test stays failed)"))
    return 0 if ok else 1


def cmd_forward(args: argparse.Namespace) -> int:
    from basebot.regimes.strategies.slow_trend_daily import DailyConfig
    from basebot.regimes.watch import WatchConfig, forward_status_text

    ex = load_execution_config("config/execution.yaml")
    print(forward_status_text(DailyConfig.load(), WatchConfig.load(), ex))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    from basebot.regimes.watch import run

    return run(args)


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
    sub.add_parser("filter")
    wa = sub.add_parser("watch", help="24/7 watch-only agent (no orders)")
    wa.add_argument("--max-ticks", type=int, default=None)
    sub.add_parser("experiment", help="run the pre-registered slow_trend test")
    sub.add_parser("forward", help="status of the forward test (simulated, no money)")
    b = sub.add_parser("backtest")
    b.add_argument("--cost-mult", type=float, default=1.0)
    args = ap.parse_args(argv)
    return {
        "fetch": cmd_fetch,
        "show": cmd_show,
        "proof": cmd_proof,
        "live": cmd_live,
        "filter": cmd_filter,
        "backtest": cmd_backtest,
        "watch": cmd_watch,
        "experiment": cmd_experiment,
        "forward": cmd_forward,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
