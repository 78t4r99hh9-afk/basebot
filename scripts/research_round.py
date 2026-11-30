"""Run a pre-registered research round: .venv/bin/python scripts/research_round.py PLAN.yaml

Development: samples whose label horizon ends before the hold-out, split by fit()
into train / calibrate / dev-test. A hypothesis passes only if it meets every
criterion in the plan on dev-test. At most one passing configuration is then
evaluated once on the hold-out. Results are written next to the plan.
"""

from __future__ import annotations

import copy
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from basebot.config import (
    load_execution_config,
    load_risk_config,
    parse_strategy_config,
)
from basebot.research.dataset import build_samples, prepare
from basebot.research.fit import FitError, _metrics, fit
from basebot.research.history import load_all


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def passes(m: dict[str, Any], c: dict[str, Any]) -> list[str]:
    fails = []
    if not m["ece"] <= c["max_ece"]:
        fails.append(f"ece {m['ece']:.3f} > {c['max_ece']}")
    if m["n_above_floor"] < c["min_n_above_floor"]:
        fails.append(f"n_above_floor {m['n_above_floor']} < {c['min_n_above_floor']}")
    wr = m["win_rate_above_floor"]
    if wr is None or wr < c["min_win_rate_above_floor"]:
        fails.append(f"win_rate_above_floor {wr} < {c['min_win_rate_above_floor']}")
    avg = m["mean_net_ret_pct_above_floor"]
    if avg is None or not avg > c["min_avg_net_ret_pct_above_floor"]:
        fails.append(f"avg_net_above_floor {avg} <= {c['min_avg_net_ret_pct_above_floor']}")
    return fails


def main(plan_path: str) -> int:
    plan_file = Path(plan_path)
    plan = yaml.safe_load(plan_file.read_text())
    risk = load_risk_config("config/risk.yaml")
    ex = load_execution_config("config/execution.yaml")
    base_raw = yaml.safe_load(Path("config/strategy.yaml").read_text())
    hold = int(plan["data"]["holdout_start_ts"])
    hs_all = load_all(Path(plan["data"]["history_dir"]))
    crit = plan["criteria"]
    results: dict[str, Any] = {
        "plan": str(plan_file),
        "run_at": datetime.now(UTC).isoformat(),
        "holdout_start": datetime.fromtimestamp(hold, UTC).isoformat(),
        "hypotheses": {},
    }
    fitted: dict[str, Any] = {}
    for h in [
        {"id": "baseline", "strategy_overrides": {}, "min_liquidity_usd": None},
        *plan["hypotheses"],
    ]:
        strat = parse_strategy_config(yaml.safe_dump(merge(base_raw, h["strategy_overrides"])))
        hs = [
            x
            for x in hs_all
            if h["min_liquidity_usd"] is None or x.liquidity_usd >= h["min_liquidity_usd"]
        ]
        samples = build_samples([prepare(x, strat, ex) for x in hs], strat)
        dev = samples.take(samples.exit_ts < hold)
        row: dict[str, Any] = {
            "pools": len(hs),
            "dev_candidates": len(dev),
            "dev_all_candidates_win_rate": round(float(dev.y.mean()), 3) if len(dev) else None,
            "dev_all_candidates_avg_net_pct": (
                round(float(dev.net_ret.mean() * 100), 2) if len(dev) else None
            ),
        }
        try:
            art = fit(dev, len(hs), strat, risk)
        except FitError as e:
            row |= {"fit_error": str(e), "passed": False, "fails": ["fit failed"]}
        else:
            m = art.test.model_dump()
            m.pop("reliability")
            row |= {"dev_test": m, "max_calibrated_p": round(max(art.iso_probs), 3)}
            fails = passes(m, crit) if h["id"] != "baseline" else ["baseline (reference only)"]
            row |= {"passed": not fails, "fails": fails}
            fitted[h["id"]] = (art, strat, samples)
        results["hypotheses"][h["id"]] = row
        print(
            f"{h['id']:<18} pools={row['pools']:<3} dev_candidates={row['dev_candidates']:<5} "
            f"all-cand win={row['dev_all_candidates_win_rate']} "
            f"avg_net%={row['dev_all_candidates_avg_net_pct']}  "
            f"-> {'PASS' if row['passed'] else 'fail: ' + '; '.join(row['fails'])}"
        )

    winners = [k for k, v in results["hypotheses"].items() if v.get("passed")]
    if winners:
        best = max(
            winners,
            key=lambda k: results["hypotheses"][k]["dev_test"]["mean_net_ret_pct_above_floor"],
        )
        art, strat, samples = fitted[best]
        ho = samples.take(samples.ts >= hold)
        p = art.predict(ho.x) if len(ho) else np.zeros(0)
        hm = _metrics(p, ho, risk.min_confidence, strat.calibration.reliability_bins).model_dump()
        results["holdout"] = {"hypothesis": best, **hm}
        print(f"HOLD-OUT ({best}): {json.dumps(hm, default=str)}")
    else:
        results["holdout"] = None
        print("No hypothesis passed on development data. Hold-out not used.")
    out = plan_file.with_name(plan_file.stem + ".results.json")
    out.write_text(json.dumps(results, indent=1, default=str))
    print(f"results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
