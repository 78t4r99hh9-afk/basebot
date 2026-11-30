"""`python -m basebot.research {fetch,fit,backtest,decide}`

fetch     download bar history for the tradable research universe (slow, rate limited)
fit       label candidates, fit the model + calibration, write the artifact, report
backtest  out-of-sample portfolio backtest: model vs. all-candidates vs. random entries
decide    live: what the reflex would do right now on each pool (no orders placed)
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from basebot.clock import SystemClock
from basebot.config import (
    ConfigError,
    DataConfig,
    ExecutionConfig,
    RiskConfig,
    StrategyConfig,
    load_data_config,
    load_execution_config,
    load_risk_config,
    load_strategy_config,
)
from basebot.constants import MS_PER_SECOND
from basebot.data.http import HttpxTransport, SourceError
from basebot.data.wiring import build_stack
from basebot.reflex.bars import Bar, normalize, step_seconds
from basebot.reflex.features import compute_features
from basebot.reflex.model import CalibrationArtifact, SplitMetrics
from basebot.reflex.regime import classify
from basebot.reflex.strategy import Reflex, ReflexState, is_candidate
from basebot.research import backtest as bt
from basebot.research.dataset import build_samples, prepare
from basebot.research.fit import FitError, fit
from basebot.research.history import fetch_histories, load_all, save


def _cfg() -> tuple[RiskConfig, DataConfig, ExecutionConfig, StrategyConfig]:
    return (
        load_risk_config("config/risk.yaml"),
        load_data_config("config/data.yaml"),
        load_execution_config("config/execution.yaml"),
        load_strategy_config("config/strategy.yaml"),
    )


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def _print_split(name: str, m: SplitMetrics, floor: float) -> None:
    fmt = _fmt
    print(
        f"  {name:<10} n={m.n:<6} base_rate={m.base_rate:.3f} brier={m.brier:.4f} "
        f"ece={m.ece:.4f} auc={m.auc:.3f} | p>={floor:.2f}: n={m.n_above_floor} "
        f"win={fmt(m.win_rate_above_floor)} avg_net%={fmt(m.mean_net_ret_pct_above_floor)} "
        f"(all candidates avg_net%={fmt(m.mean_net_ret_pct_all)})"
    )


def cmd_fetch() -> int:
    risk, data, ex, strat = _cfg()
    clock = SystemClock()
    t = HttpxTransport(data.http)
    stack = build_stack(data, risk, t, clock, sleep=time.sleep)
    hs = fetch_histories(stack, risk, data, ex, strat, clock)
    d = Path(strat.research.history_dir)
    for h in hs:
        save(h, d)
    print(f"saved {len(hs)} pool histories to {d}")
    stack.snapshots.close()
    return 0


def cmd_fit() -> int:
    risk, _, ex, strat = _cfg()
    hs = load_all(Path(strat.research.history_dir))
    if not hs:
        print("no history; run fetch first", file=sys.stderr)
        return 1
    prepared = [prepare(h, strat, ex) for h in hs]
    samples = build_samples(prepared, strat)
    costs = [p.cost_bps for p in prepared]
    print(
        f"{len(hs)} pools, {sum(len(p.bars) for p in prepared)} bars, "
        f"{len(samples)} labeled candidates; cost/side median {statistics.median(costs):.0f} bps"
    )
    try:
        art = fit(samples, len(hs), strat, risk)
    except FitError as e:
        print(f"fit failed: {e}", file=sys.stderr)
        return 1
    art.save(Path(strat.research.artifact_path))
    print(f"test window {art.test_window[0]:%m-%d %H:%M} .. {art.test_window[1]:%m-%d %H:%M} UTC")
    for name, m in (("train", art.train), ("calibrate", art.calibrate), ("test", art.test)):
        _print_split(name, m, risk.min_confidence)
    print("  test reliability (predicted -> observed, n):")
    for mp, oy, c in art.test.reliability:
        print(f"    {mp:.2f} -> {oy:.2f}  ({c})")
    print("  weights:", {f: f"{w:+.3f}" for f, w in zip(art.features, art.weights, strict=True)})
    problems = art.validity(datetime.now(UTC), strat)
    print(f"calibration valid: {not problems} {problems or ''}")
    print(f"artifact: {strat.research.artifact_path}")
    return 0


def cmd_backtest() -> int:
    risk, _, ex, strat = _cfg()
    art = CalibrationArtifact.load(Path(strat.research.artifact_path))
    if art is None:
        print("no artifact; run fit first", file=sys.stderr)
        return 1
    hs = load_all(Path(strat.research.history_dir))
    prepared = [prepare(h, strat, ex) for h in hs]
    start = int(art.test_window[0].timestamp())
    m = bt.run(prepared, strat, risk, art, start, bt.Mode.MODEL)
    a = bt.run(prepared, strat, risk, art, start, bt.Mode.ALL_CANDIDATES)
    n_bars = sum(1 for p in prepared for b in p.bars if b.ts >= start)
    # match the random baseline's entry rate to the model, or to all candidates
    # when the model does not trade, so the comparison has something to compare
    n_ref = len(m.trades) or len(a.trades)
    prob = n_ref / max(n_bars, 1)
    rnd = [
        bt.run(
            prepared,
            strat,
            risk,
            art,
            start,
            bt.Mode.RANDOM,
            prob,
            strat.backtest.random_baseline_seed + i,
        )
        for i in range(strat.backtest.random_baseline_runs)
    ]
    eq0 = risk.starting_equity_paper
    print(
        f"out-of-sample window {datetime.fromtimestamp(m.start_ts, UTC):%m-%d %H:%M} .. "
        f"{datetime.fromtimestamp(m.end_ts, UTC):%m-%d %H:%M} UTC, {len(prepared)} pools"
    )
    for name, r in (("model", m), ("all_candidates", a)):
        s = r.summary(eq0)
        print(
            f"  {name:<15} "
            + "  ".join(f"{k}={v:.2f}" for k, v in s.items())
            + f"  proposed={r.entries_proposed} halts={r.halts}"
        )
        if r.rejections:
            print(f"  {'':<15} risk rejections: {dict(r.rejections)}")
    rs = [r.summary(eq0) for r in rnd]
    keys = rs[0].keys() if rs else []
    print(
        f"  {'random (median)':<15} "
        + "  ".join(f"{k}={float(np.nanmedian([x[k] for x in rs])):.2f}" for k in keys)
    )
    if m.trades:
        print("  model trades by exit:", dict(Counter(t.reason for t in m.trades)))
    return 0


def cmd_decide() -> int:
    risk, data, _, strat = _cfg()
    art = CalibrationArtifact.load(Path(strat.research.artifact_path))
    reflex = Reflex(strat, art)
    clock = SystemClock()
    t = HttpxTransport(data.http)
    stack = build_stack(data, risk, t, clock, sleep=time.sleep)
    hs = load_all(Path(strat.research.history_dir))
    step = step_seconds(strat.bars.timeframe_minutes)
    print(f"calibration problems: {reflex.calibration_problems(clock.now()) or 'none'}")
    stack.snapshots.prepare([h.pool for h in hs])
    t0 = time.perf_counter()
    batch = stack.snapshots.build([h.pool for h in hs])
    snap_ms = (time.perf_counter() - t0) * MS_PER_SECOND
    lat: list[float] = []
    for h in hs:
        try:
            fresh = stack.gecko.ohlcv(h.pool, h.token, strat.bars.timeframe_minutes, None)
        except SourceError as e:
            print(f"{h.symbol:<10} history refresh failed: {e}")
            continue
        bars = normalize([*(Bar(*b) for b in h.bars), *(Bar(*b) for b in fresh)], step)
        s = batch.snapshots.get(h.pool)
        t1 = time.perf_counter()
        feats = compute_features(bars, strat.features)
        row = feats[-1]
        regime = classify(row, strat.regime)
        out = reflex.decide(
            ReflexState(
                h.token, clock.now(), row, regime, bars[-1], True, risk.starting_equity_paper, None
            )
        )
        lat.append((time.perf_counter() - t1) * MS_PER_SECOND)
        d = out.decision
        cand = is_candidate(row, regime, strat.entry)
        px = f"${s.price_usd:.6g}" if s and s.price_usd else "-"
        print(
            f"{h.symbol:<10} {regime:<11} candidate={cand!s:<5} {d.action:<4} "
            f"conf={d.confidence:.2f} calibrated={d.calibrated} price={px}"
        )
    print(
        f"snapshot {snap_ms:.0f} ms for {len(hs)} pools; features+regime+decide per pool: "
        f"median {statistics.median(lat):.1f} ms, max {max(lat):.1f} ms"
        if lat
        else ""
    )
    stack.snapshots.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basebot.research")
    ap.add_argument("cmd", choices=["fetch", "fit", "backtest", "decide"])
    args = ap.parse_args(argv)
    try:
        return {"fetch": cmd_fetch, "fit": cmd_fit, "backtest": cmd_backtest, "decide": cmd_decide}[
            args.cmd
        ]()
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
