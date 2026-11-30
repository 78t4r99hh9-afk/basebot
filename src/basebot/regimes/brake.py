"""Emergency brake (config.yaml section 7). Plain code, no AI judgment, run before EVERY
order. The same function is used by the backtest and (later) the paper runner.

Exits are never blocked by the brake: a stop or time exit must always be able to sell.
They still count toward the order rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from basebot.constants import SECONDS_PER_HOUR

PACIFIC = ZoneInfo("America/Los_Angeles")


@dataclass(frozen=True)
class BrakeConfig:
    max_drawdown_pct: float
    max_daily_loss_pct: float
    max_open_positions: int
    max_orders_per_hour: int
    max_data_age_bars: int
    max_entry_cost_pct: float
    risk_per_trade_pct: float
    max_position_pct: float
    max_exposure_pct: float
    max_pool_share_pct: float

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> BrakeConfig:
        raw = yaml.safe_load(Path(path).read_text())
        c, m = raw["emergency_brake"]["checks"], raw["money"]
        also = raw["emergency_brake"]["also_checked_before_every_order"]
        return cls(
            max_drawdown_pct=float(c["1_drawdown_from_peak_below_pct"]),
            max_daily_loss_pct=float(c["2_daily_loss_below_pct"]),
            max_open_positions=int(c["3_max_open_positions"]),
            max_orders_per_hour=int(c["4_max_orders_per_hour_all_tokens"]),
            max_data_age_bars=int(c["6_price_data_max_age_bars"]),
            max_entry_cost_pct=float(also["max_all_in_cost_entry_pct"]),
            risk_per_trade_pct=float(m["max_risk_per_trade_pct"]),
            max_position_pct=float(m["max_position_pct_of_equity"]),
            max_exposure_pct=float(m["max_total_exposure_pct_of_equity"]),
            max_pool_share_pct=float(m["max_position_pct_of_pool_liquidity"]),
        )


@dataclass
class BrakeState:
    peak_equity: float
    day: str = ""
    day_start_equity: float = 0.0
    halted: str | None = None  # 15% drawdown: stays set until a human restarts
    daily_blocked: bool = False
    order_times: list[int] = field(default_factory=list)

    def on_mark(self, ts: int, equity: float, cfg: BrakeConfig) -> list[str]:
        """Update peak / day / drawdown with the latest equity. Returns new alerts."""
        alerts: list[str] = []
        day = datetime.fromtimestamp(ts, PACIFIC).date().isoformat()
        if day != self.day:
            self.day, self.day_start_equity, self.daily_blocked = day, equity, False
        self.peak_equity = max(self.peak_equity, equity)
        dd = (1 - equity / self.peak_equity) * 100
        if self.halted is None and dd >= cfg.max_drawdown_pct:
            self.halted = (
                f"drawdown {dd:.1f}% >= {cfg.max_drawdown_pct:g}%: OFF until manual restart"
            )
            alerts.append(self.halted)
        loss = (1 - equity / self.day_start_equity) * 100 if self.day_start_equity else 0.0
        if not self.daily_blocked and loss >= cfg.max_daily_loss_pct:
            self.daily_blocked = True
            alerts.append(
                f"daily loss {loss:.2f}% >= {cfg.max_daily_loss_pct:g}%: no entries today"
            )
        return alerts

    def orders_last_hour(self, ts: int) -> int:
        self.order_times = [t for t in self.order_times if ts - t < SECONDS_PER_HOUR]
        return len(self.order_times)


def check_entry(
    st: BrakeState,
    cfg: BrakeConfig,
    ts: int,
    open_positions: int,
    has_stop: bool,
    data_age_bars: int,
    token_passes_filter: bool,
    entry_cost_pct: float,
) -> list[str]:
    """Every failed check, in words. Empty list = the order may go out."""
    fails: list[str] = []
    if st.halted:
        fails.append(st.halted)
    if st.daily_blocked:
        fails.append("daily loss cap hit")
    if open_positions >= cfg.max_open_positions:
        fails.append(f"{open_positions} open positions (max {cfg.max_open_positions})")
    if st.orders_last_hour(ts) >= cfg.max_orders_per_hour:
        fails.append(f"order rate {cfg.max_orders_per_hour}/hour reached")
    if not has_stop:
        fails.append("no stop attached")
    if data_age_bars > cfg.max_data_age_bars:
        fails.append(f"price data {data_age_bars} bars old (max {cfg.max_data_age_bars})")
    if not token_passes_filter:
        fails.append("token fails token filter")
    if entry_cost_pct > cfg.max_entry_cost_pct:
        fails.append(f"all-in cost {entry_cost_pct:.2f}% > {cfg.max_entry_cost_pct:g}%")
    return fails
