"""Run a pre-registered experiment through the Gate 3 walk-forward and judge it against
its own pass criteria. Development data only: the holdout is never read."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from basebot.regimes.backtest import Costs, Result, TokenData, buy_and_hold, simulate
from basebot.regimes.brake import BrakeConfig
from basebot.regimes.strategies import Params
from basebot.regimes.strategies.slow_trend import NAME, SlowConfig, planner
from basebot.regimes.walkforward import DAY, Holdout, WFConfig, usable_start


@dataclass
class FoldOut:
    test: tuple[int, int]
    avg_days: int
    on: bool
    result: Result
    bh_ratio: float


def run_slow_trend(
    data: Sequence[TokenData],
    base: Params,
    wf: WFConfig,
    sc: SlowConfig,
    costs: Costs,
    cfg: BrakeConfig,
    hold: Holdout,
    equity: float,
    bar_minutes: int,
) -> list[FoldOut]:
    out: list[FoldOut] = []
    a, eq = usable_start(data), equity
    on_set = frozenset({NAME})
    while True:
        tr = (a, a + wf.train_days * DAY)
        te = (tr[1], min(tr[1] + wf.test_days * DAY, hold.start))
        if te[1] - te[0] < DAY:
            break
        assert te[1] <= hold.start, "experiment must never touch the holdout"
        best = max(
            (
                (
                    simulate(
                        data, base, costs, cfg, *tr, equity, on_set, planner(sc, d, bar_minutes)
                    ),
                    d,
                )
                for d in sc.avg_days_grid
            ),
            key=lambda x: (x[0].end_equity, -len(x[0].trades)),
        )
        r_train, d = best
        on = r_train.end_equity > equity
        r = simulate(
            data,
            base,
            costs,
            cfg,
            *te,
            eq,
            on_set if on else frozenset(),
            planner(sc, d, bar_minutes),
        )
        out.append(FoldOut(te, d, on, r, buy_and_hold(data, costs, *te, eq) / eq))
        eq = r.end_equity
        a += wf.test_days * DAY
    return out
