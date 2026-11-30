"""Walk-forward test and the holdout lock (config.yaml gates 3 and 4).

Timeline (all tokens share one clock):
  [warm-up: 14 days, no regimes] [development: walk-forward] [holdout: most recent 20%]
Walk-forward inside development: tune on 28 days, test on the next 14 unseen days, roll
forward 14 days, repeat. Tuning may only pick from the 27 grid combinations in config.yaml
and switch off a strategy that lost money in training.

The holdout boundary is written to var/regimes/holdout.json the first time and never moves.
Nothing in this module reads data at or after it; Gate 4 opens it exactly once.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import yaml

from basebot.constants import HOURS_PER_DAY, SECONDS_PER_HOUR
from basebot.regimes.backtest import Costs, Result, TokenData, buy_and_hold, simulate
from basebot.regimes.brake import BrakeConfig
from basebot.regimes.strategies import Params
from basebot.regimes.tagger import Regime

DAY = HOURS_PER_DAY * SECONDS_PER_HOUR
ALL = frozenset({"CALM", "RANGING", "NERVOUS"})


@dataclass(frozen=True)
class WFConfig:
    train_days: int
    test_days: int
    holdout_pct: float
    grid: dict[str, list[float]]

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> WFConfig:
        g = yaml.safe_load(Path(path).read_text())["gates"]["gate_3"]
        return cls(
            int(g["train_days"]), int(g["test_days"]), float(g["holdout_pct"]), g["tuning_grid"]
        )

    def combos(self, base: Params) -> list[Params]:
        keys = list(self.grid)
        return [
            replace(base, **dict(zip(keys, vals, strict=True)))  # type: ignore[arg-type]
            for vals in itertools.product(*(self.grid[k] for k in keys))
        ]


@dataclass(frozen=True)
class Holdout:
    start: int  # first second of the holdout
    end: int
    locked_at: str
    used: list[str]  # timestamps of every time it was opened (Gate 4: must be one)


def usable_start(data: Sequence[TokenData]) -> int:
    """First bar (any token) with a real regime, i.e. after the 14-day warm-up."""
    return min(
        t.bars[i].ts for t in data for i, g in enumerate(t.tags) if g.regime is not Regime.UNKNOWN
    )


def lock_holdout(data: Sequence[TokenData], wf: WFConfig, path: Path) -> Holdout:
    if path.exists():
        return Holdout(**json.loads(path.read_text()))
    start = usable_start(data)
    end = max(t.bars[-1].ts for t in data) + (data[0].bars[1].ts - data[0].bars[0].ts)
    h_start = end - int((end - start) * wf.holdout_pct / 100)
    h = Holdout(h_start, end, datetime.now(UTC).isoformat(), [])
    path.write_text(json.dumps(h.__dict__, indent=1))
    return h


@dataclass
class Fold:
    train: tuple[int, int]
    test: tuple[int, int]
    params: Params
    enabled: frozenset[str]
    train_result: Result
    test_result: Result
    bh_start: float
    bh_end: float


def _by_strategy(r: Result) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in r.trades:
        out[t.strategy] = out.get(t.strategy, 0.0) + t.pnl_usd
    return out


def tune(
    data: Sequence[TokenData],
    base: Params,
    wf: WFConfig,
    costs: Costs,
    cfg: BrakeConfig,
    a: int,
    b: int,
    equity: float,
) -> tuple[Params, frozenset[str], Result]:
    best: tuple[float, int, Params, Result] | None = None
    for p in wf.combos(base):
        r = simulate(data, p, costs, cfg, a, b, equity)
        key = (r.end_equity, -len(r.trades))
        if best is None or key > (best[0], best[1]):
            best = (r.end_equity, -len(r.trades), p, r)
    assert best is not None
    _, _, p, r = best
    enabled = frozenset(s for s, pnl in _by_strategy(r).items() if pnl > 0)
    return p, enabled, r


def walk_forward(
    data: Sequence[TokenData],
    base: Params,
    wf: WFConfig,
    costs: Costs,
    cfg: BrakeConfig,
    holdout: Holdout,
    equity: float,
) -> list[Fold]:
    start = usable_start(data)
    folds: list[Fold] = []
    a = start
    eq = equity
    while True:
        tr = (a, a + wf.train_days * DAY)
        te = (tr[1], min(tr[1] + wf.test_days * DAY, holdout.start))
        if te[1] - te[0] < DAY:
            break
        assert te[1] <= holdout.start, "walk-forward must never touch the holdout"
        p, enabled, r_train = tune(data, base, wf, costs, cfg, *tr, equity)
        r_test = simulate(data, p, costs, cfg, *te, eq, enabled)
        bh = buy_and_hold(data, costs, *te, eq)
        folds.append(Fold(tr, te, p, enabled, r_train, r_test, eq, bh))
        eq = r_test.end_equity
        a += wf.test_days * DAY
    return folds
