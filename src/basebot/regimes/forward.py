"""Forward test status (no money). Replays the pre-registered SLOW_TREND_DAILY rules over
data from the test's start until now, with the same engine, costs and brake as Gate 3.
Replaying (instead of keeping live state) makes it restart-proof and impossible to tweak.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from basebot.data.models import PoolInfo
from basebot.regimes.backtest import DAY_SECONDS, Costs, TokenData, buy_and_hold, simulate
from basebot.regimes.brake import BrakeConfig
from basebot.regimes.config import RegimeConfig
from basebot.regimes.feed import BarHistory
from basebot.regimes.liquidity import LiquidityHistory
from basebot.regimes.strategies import Params
from basebot.regimes.strategies.slow_trend_daily import NAME, DailyConfig, planner
from basebot.regimes.tagger import tag_series

VAR = Path("var/regimes")


def stress_mult(path: str | Path = "config.yaml") -> float:
    """Gate 4's stress test factor (fees and slippage doubled), from config.yaml."""
    return float(yaml.safe_load(Path(path).read_text())["gates"]["gate_4"]["stress_cost_mult"])


def forward_pools(dc: DailyConfig) -> list[dict[str, object]]:
    out: list[dict[str, object]] = json.loads(dc.universe_file.read_text())
    return out


def forward_infos(dc: DailyConfig) -> list[PoolInfo]:
    return [PoolInfo.model_validate(c["info"]) for c in forward_pools(dc)]


@dataclass
class Status:
    started: bool
    day: int
    days: int
    trades: int
    open_now: list[str]
    net_pct: float
    net_pct_x2: float
    bh_pct: float
    max_dd_pct: float
    criteria: dict[str, bool]
    complete: bool

    def text(self) -> str:
        if not self.started:
            return "Forward test (simulated, no money): starts 2026-12-01 00:00 UTC."
        head = (
            f"Forward test slow_trend_daily (simulated, no money): day {self.day} of "
            f"{self.days}. Trades {self.trades}; open now: "
            f"{', '.join(self.open_now) or 'none'}. Result after costs {self.net_pct:+.2f}% "
            f"(costs x2: {self.net_pct_x2:+.2f}%) vs buy-and-hold {self.bh_pct:+.2f}%; "
            f"max drawdown {self.max_dd_pct:.2f}%."
        )
        if not self.complete:
            return head + " Too early to judge: verdict on day " + str(self.days) + "."
        verdict = "PASSED" if all(self.criteria.values()) else "FAILED"
        lines = [head, f"FORWARD TEST COMPLETE: {verdict}"]
        lines += [f"- {'PASS' if v else 'FAIL'} {k}" for k, v in self.criteria.items()]
        return "\n".join(lines)


def status(
    dc: DailyConfig,
    rc: RegimeConfig,
    brake: BrakeConfig,
    base: Params,
    costs: Costs,
    equity: float,
    now_ts: int,
    passes: Callable[[str], bool],
) -> Status:
    if now_ts < dc.start_ts + rc.bar_seconds:
        return Status(False, 0, dc.days, 0, [], 0.0, 0.0, 0.0, 0.0, {}, False)
    end = min(now_ts - now_ts % rc.bar_seconds, dc.start_ts + dc.days * DAY_SECONDS)
    bars_dir, liq_dir = BarHistory(None, VAR / "bars"), LiquidityHistory(None, VAR / "liquidity")  # type: ignore[arg-type]
    data = []
    for c in forward_pools(dc):
        pool = str(c["pool"])
        bars = bars_dir.bars(pool, rc.bar_seconds)
        if not bars:
            continue
        liq = liq_dir.samples(pool)
        info = PoolInfo.model_validate(c["info"])
        liq_usd = (
            float(
                json.loads((VAR / "filter.json").read_text()).get(pool, {}).get("liquidity_usd")
                or 0
            )
            if (VAR / "filter.json").exists()
            else 0.0
        )
        data.append(
            TokenData(
                str(c["symbol"]),
                bars,
                tag_series(bars, liq, rc),
                float(info.fee_bps or 0),
                liq_usd,
                liq,
                passes(pool),
            )
        )
    on = frozenset({NAME})
    step = rc.bar_seconds
    r = simulate(data, base, costs, brake, dc.start_ts, end, equity, on, planner(dc, step))
    r2 = simulate(
        data,
        base,
        Costs(costs.haircut_bps, costs.gas_usd, costs.mult * stress_mult()),
        brake,
        dc.start_ts,
        end,
        equity,
        on,
        planner(dc, step),
    )
    bh = (buy_and_hold(data, costs, dc.start_ts, end, equity) / equity - 1) * 100
    last = end - step
    open_now = [t.sym for t in r.trades if t.why_out == "end of test window" and t.exit_ts >= last]
    day = (end - dc.start_ts) // DAY_SECONDS
    criteria = {
        "net result after costs > 0": r.net_pct > 0,
        "beats buy-and-hold": r.net_pct > bh,
        "max drawdown < 15%": r.max_dd_pct < brake.max_drawdown_pct,
        "profitable with costs doubled": r2.net_pct > 0,
        f"at least {dc.min_trades} trades": len(r.trades) >= dc.min_trades,
    }
    return Status(
        True,
        day,
        dc.days,
        len(r.trades),
        open_now,
        r.net_pct,
        r2.net_pct,
        bh,
        r.max_dd_pct,
        criteria,
        day >= dc.days,
    )
