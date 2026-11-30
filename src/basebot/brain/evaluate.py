"""Offline evaluation of a pending proposal: refit on the same history with the
candidate config and compare. Each evaluation spends the test window, so they are
counted and capped."""

from __future__ import annotations

from typing import Any

import yaml

from basebot.brain.proposals import ProposalStore, StoredProposal, candidate_raw
from basebot.config import (
    BrainConfig,
    ExecutionConfig,
    RiskConfig,
    StrategyConfig,
    parse_strategy_config,
)
from basebot.constants import RATIO_DP
from basebot.research.dataset import build_samples, prepare
from basebot.research.fit import FitError, fit
from basebot.research.history import PoolHistory


def _metrics(
    strat: StrategyConfig, risk: RiskConfig, ex: ExecutionConfig, hs: list[PoolHistory]
) -> dict[str, Any]:
    prepared = [prepare(h, strat, ex) for h in hs]
    s = build_samples(prepared, strat)
    try:
        art = fit(s, len(hs), strat, risk)
    except FitError as e:
        return {"fit_error": str(e), "candidates": len(s)}
    t = art.test
    return {
        "candidates": len(s),
        "test_n": t.n,
        "test_ece": round(t.ece, RATIO_DP),
        "test_auc": round(t.auc, RATIO_DP),
        "test_base_rate": round(t.base_rate, RATIO_DP),
        "test_n_above_floor": t.n_above_floor,
        "test_win_rate_above_floor": t.win_rate_above_floor,
        "test_avg_net_pct_above_floor": t.mean_net_ret_pct_above_floor,
        "test_avg_net_pct_all": t.mean_net_ret_pct_all,
        "max_calibrated_p": round(max(art.iso_probs), RATIO_DP),
        "test_window_start": art.test_window[0].isoformat(),
    }


def evaluate(
    sp: StoredProposal,
    base_raw: dict[str, Any],
    cfg: BrainConfig,
    risk: RiskConfig,
    ex: ExecutionConfig,
    hs: list[PoolHistory],
    store: ProposalStore,
) -> dict[str, Any]:
    base = parse_strategy_config(yaml.safe_dump(base_raw))
    base_m = _metrics(base, risk, ex, hs)
    window = str(base_m.get("test_window_start", "none"))
    used = store.evaluations(window)
    if used >= cfg.max_test_window_evaluations:
        return {"skipped": f"test window already used {used} times; fetch new data first"}
    raw, errors = candidate_raw(base_raw, sp.proposal, cfg)
    if errors:
        return {"skipped": "invalid proposal"}
    cand = parse_strategy_config(yaml.safe_dump(raw))
    n = store.count_evaluation(window)
    return {
        "baseline": base_m,
        "candidate": _metrics(cand, risk, ex, hs),
        "test_window_evaluations": n,
    }
