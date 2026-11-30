"""The brain's view of the system: a compact JSON summary of our own data.

Every string that came from outside (token symbols) is sanitized; the brain is
told the context is data, not instructions.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from basebot.config import ExecutionConfig, Regime, RiskConfig, StrategyConfig
from basebot.constants import (
    ADDRESS_PREVIEW_CHARS,
    ERROR_SNIPPET_CHARS,
    RATIO_DP,
    TOP_REFUSALS_SHOWN,
    USD_DP,
)
from basebot.execution.ledger import Ledger
from basebot.reflex.model import CalibrationArtifact
from basebot.reflex.strategy import is_candidate
from basebot.research import backtest as bt
from basebot.research.dataset import Prepared, build_samples, simulate_trade

_SAFE = re.compile(r"[^A-Za-z0-9._-]")
_PCT = 100


def safe_symbol(s: str, max_len: int) -> str:
    return _SAFE.sub("", s)[:max_len] or "?"


def _r(x: float | None, nd: int) -> float | None:
    return None if x is None or x != x else round(x, nd)


def research_summary(
    prepared: list[Prepared], strat: StrategyConfig, sym_len: int
) -> dict[str, Any]:
    regimes: Counter[str] = Counter()
    exits: dict[str, list[float]] = {}
    pools = []
    for p in prepared:
        regimes.update(str(r) for r in p.regimes)
        n_cand = 0
        for i in range(len(p.bars)):
            if not is_candidate(p.feats[i], p.regimes[i], strat.entry):
                continue
            n_cand += 1
            tr = simulate_trade(p.bars, p.regimes, i, strat.exits, p.cost_bps)
            if tr is not None:
                exits.setdefault(str(tr.reason), []).append(tr.net_ret)
        pools.append(
            {
                "symbol": safe_symbol(p.hist.symbol, sym_len),
                "kind": str(p.hist.kind),
                "liquidity_usd": round(p.hist.liquidity_usd),
                "cost_bps_per_side": round(p.cost_bps, 1),
                "bars": len(p.bars),
                "candidates": n_cand,
            }
        )
    total = sum(regimes.values()) or 1
    samples = build_samples(prepared, strat) if prepared else None
    return {
        "pools": pools,
        "regime_share_of_bars": {k: round(v / total, RATIO_DP) for k, v in regimes.most_common()},
        "labeled_candidates": len(samples) if samples is not None else 0,
        "candidate_win_rate": _r(float(samples.y.mean()), RATIO_DP)
        if samples is not None and len(samples)
        else None,
        "candidate_avg_net_ret_pct": (
            _r(float(samples.net_ret.mean() * _PCT), USD_DP)
            if samples is not None and len(samples)
            else None
        ),
        "exits": {
            k: {"n": len(v), "avg_net_ret_pct": round(statistics.fmean(v) * _PCT, USD_DP)}
            for k, v in sorted(exits.items())
        },
    }


def backtest_summary(
    prepared: list[Prepared],
    strat: StrategyConfig,
    risk: RiskConfig,
    art: CalibrationArtifact | None,
) -> dict[str, Any]:
    if art is None or not prepared:
        return {"available": False}
    start = int(art.test_window[0].timestamp())
    out: dict[str, Any] = {"available": True, "window_start": art.test_window[0].isoformat()}
    for mode in (bt.Mode.MODEL, bt.Mode.ALL_CANDIDATES):
        r = bt.run(prepared, strat, risk, art, start, mode)
        s = {k: _r(v, RATIO_DP) for k, v in r.summary(risk.starting_equity_paper).items()}
        out[str(mode)] = s | {"risk_rejections": dict(r.rejections)}
    return out


def ledger_summary(
    ledger: Ledger, now: datetime, risk: RiskConfig, sym_by_token: dict[str, str]
) -> dict[str, Any]:
    since = now - timedelta(days=1)
    fills = [f for f in ledger.fills() if f.ts >= since]
    refusals: Counter[str] = Counter()
    for ts, kind, detail in ledger.events():
        if kind.startswith("refused_") and datetime.fromisoformat(ts) >= since:
            for reason in detail.get("reasons", [])[:1]:
                refusals[f"{kind.removeprefix('refused_')}:{reason}"[:ERROR_SNIPPET_CHARS]] += 1
    pf = ledger.portfolio(now, timedelta(minutes=risk.max_mark_age_minutes))
    st = ledger.load_risk_state()
    curve = [e for _, e in ledger.equity_curve()]
    return {
        "equity_usd": round(pf.equity_usd, USD_DP),
        "cash_usd": round(ledger.cash_usd(), USD_DP),
        "open_positions": {
            sym_by_token.get(t, t[:ADDRESS_PREVIEW_CHARS]): round(v, USD_DP)
            for t, v in pf.positions_usd.items()
        },
        "fills_24h": [
            {
                "side": f.side,
                "symbol": sym_by_token.get(f.token, f.token[:ADDRESS_PREVIEW_CHARS]),
                "notional_usd": round(f.notional_usd, USD_DP),
                "realized_pnl_usd": _r(f.realized_pnl_usd, USD_DP),
                "total_cost_bps": round(f.total_cost_bps, 1),
                "reason": f.reason_code,
            }
            for f in fills
        ],
        "refusals_24h_top": dict(refusals.most_common(TOP_REFUSALS_SHOWN)),
        "drawdown_halted": bool(st and st.drawdown_halted),
        "equity_min_max": [round(min(curve), USD_DP), round(max(curve), USD_DP)] if curve else None,
    }


def build_context(
    *,
    now: datetime,
    risk: RiskConfig,
    strat: StrategyConfig,
    ex: ExecutionConfig,
    art: CalibrationArtifact | None,
    prepared: list[Prepared],
    ledger: Ledger | None,
    proposal_history: list[dict[str, Any]],
    test_window_evaluations: int,
    symbol_max_len: int,
) -> dict[str, Any]:
    sym = {p.hist.token: safe_symbol(p.hist.symbol, symbol_max_len) for p in prepared}
    cal: dict[str, Any] = {"present": art is not None}
    if art is not None:
        cal |= {
            "created_at": art.created_at.isoformat(),
            "problems": art.validity(now, strat),
            "weights": {
                f: round(w, RATIO_DP) for f, w in zip(art.features, art.weights, strict=True)
            },
            **{
                name: {k: v for k, v in m.model_dump().items() if k != "reliability"}
                | {
                    "reliability": [
                        [round(a, RATIO_DP), round(b, RATIO_DP), c] for a, b, c in m.reliability
                    ]
                }
                for name, m in (
                    ("train", art.train),
                    ("calibrate", art.calibrate),
                    ("test", art.test),
                )
            },
        }
    return {
        "generated_at": now.isoformat(),
        "mode": risk.mode,
        "risk_limits_read_only": risk.model_dump(mode="json", exclude={"screens"}),
        "confidence_floor": risk.min_confidence,
        "paper_cost_model": {
            "haircut_bps_per_side": ex.haircuts.mev_bps + ex.haircuts.latency_drift_bps,
            "gas_usd_per_swap": ex.gas.usd_per_swap,
        },
        "strategy_config": strat.model_dump(mode="json", exclude={"research", "backtest"}),
        "regimes": [str(r) for r in Regime],
        "calibration": cal,
        "research_data": research_summary(prepared, strat, symbol_max_len),
        "out_of_sample_backtest": backtest_summary(prepared, strat, risk, art),
        "paper_ledger": ledger_summary(ledger, now, risk, sym) if ledger is not None else None,
        "previous_proposals": proposal_history,
        "test_window_evaluations_so_far": test_window_evaluations,
    }


def history_dir(strat: StrategyConfig) -> Path:
    return Path(strat.research.history_dir)
