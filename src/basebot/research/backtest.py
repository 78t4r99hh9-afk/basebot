"""Out-of-sample portfolio backtest: the live reflex and the real RiskEngine over
historical bars, with the research cost model on every fill.

Modes:
  model           confidence from the calibration artifact (what would trade live)
  all_candidates  every entry candidate, confidence forced to 1 (does the model help?)
  random          random bars, entry rate matched to the model run (does anything help?)
Baselines bypass only the confidence floor; every risk cap and halt still applies.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

import numpy as np

from basebot.config import Regime, RiskConfig, StrategyConfig
from basebot.constants import BPS_PER_UNIT
from basebot.reflex.features import is_complete
from basebot.reflex.model import CalibrationArtifact
from basebot.reflex.strategy import PositionState, Reflex, ReflexState, advance
from basebot.research.dataset import Prepared
from basebot.risk import RiskEngine
from basebot.types import Action, Decision, MarketQuote, Portfolio

_PCT = 100


class Mode(StrEnum):
    MODEL = "model"
    ALL_CANDIDATES = "all_candidates"
    RANDOM = "random"


@dataclass
class Trade:
    symbol: str
    entry_ts: int
    exit_ts: int
    reason: str
    size_usd: float
    pnl_usd: float

    @property
    def net_ret(self) -> float:
        return self.pnl_usd / self.size_usd


@dataclass
class Result:
    mode: Mode
    start_ts: int
    end_ts: int
    trades: list[Trade] = field(default_factory=list)
    equity: list[tuple[int, float]] = field(default_factory=list)
    rejections: Counter[str] = field(default_factory=Counter)
    entries_proposed: int = 0
    halts: int = 0
    cash_end: float = 0.0
    open_cost_usd: float = 0.0  # entry cost of positions still open at the end

    def summary(self, start_equity: float) -> dict[str, float]:
        eq = np.array([e for _, e in self.equity]) if self.equity else np.array([start_equity])
        peak = np.maximum.accumulate(eq)
        rets = np.array([t.net_ret for t in self.trades])
        wins, losses = rets[rets > 0], rets[rets <= 0]
        return {
            "trades": float(len(self.trades)),
            "return_pct": float((eq[-1] / start_equity - 1) * _PCT),
            "max_drawdown_pct": float(((peak - eq) / peak).max() * _PCT),
            "win_rate": float((rets > 0).mean()) if len(rets) else float("nan"),
            "avg_net_ret_pct": float(rets.mean() * _PCT) if len(rets) else float("nan"),
            "profit_factor": float(wins.sum() / -losses.sum())
            if losses.sum() < 0
            else float("nan"),
            "pnl_usd": float(sum(t.pnl_usd for t in self.trades)),
        }


@dataclass
class _Open:
    pos: PositionState
    qty: float
    size_usd: float
    entry_ts: int


def run(
    prepared: list[Prepared],
    strat: StrategyConfig,
    risk: RiskConfig,
    artifact: CalibrationArtifact | None,
    start_ts: int,
    mode: Mode,
    random_entry_prob: float = 0.0,
    seed: int = 0,
) -> Result:
    rng = random.Random(seed)
    engine = RiskEngine(risk)
    reflex = Reflex(strat, artifact)  # exits (and entries in model mode)
    entry_reflex = Reflex(_loose_entry(strat), artifact) if mode is Mode.RANDOM else reflex
    idx: dict[int, dict[int, int]] = {
        k: {b.ts: i for i, b in enumerate(p.bars)} for k, p in enumerate(prepared)
    }
    times = sorted({b.ts for p in prepared for b in p.bars if b.ts >= start_ts})
    res = Result(mode, times[0] if times else start_ts, times[-1] if times else start_ts)
    if not times:
        return res
    t0 = datetime.fromtimestamp(times[0], UTC)
    state = engine.initial_state(t0)
    cash = risk.starting_equity_paper
    open_: dict[int, _Open] = {}
    pending: dict[int, float] = {}  # pool -> approved size, filled at next bar open
    last_close: dict[int, float] = {}

    def portfolio() -> Portfolio:
        pos = {prepared[k].hist.token: o.qty * last_close[k] for k, o in open_.items()}
        return Portfolio(equity_usd=cash + sum(pos.values()), positions_usd=pos)

    for ts in times:
        now = datetime.fromtimestamp(ts, UTC)
        for k, p in enumerate(prepared):
            i = idx[k].get(ts)
            if i is None:
                continue
            bar, regime, row, c = p.bars[i], p.regimes[i], p.feats[i], p.cost_bps
            keep = 1 - c / BPS_PER_UNIT
            if k in pending:  # fill an entry approved on the previous bar
                size = pending.pop(k)
                if size <= cash:
                    cash -= size
                    q = size * keep / bar.open
                    pos = PositionState(bar.open, bar.open, 0, size)
                    open_[k] = _Open(pos, q, size, ts)
            if k in open_:
                o = open_[k]
                out = reflex.decide(
                    ReflexState(p.hist.token, now, row, regime, bar, True, 0.0, o.pos)
                )
                if out.decision.action is Action.SELL and out.exit_price_hint is not None:
                    proceeds = o.qty * out.exit_price_hint * keep
                    cash += proceeds
                    res.trades.append(
                        Trade(
                            p.hist.symbol,
                            o.entry_ts,
                            ts,
                            str(out.exit_reason),
                            o.size_usd,
                            proceeds - o.size_usd,
                        )
                    )
                    del open_[k]
                else:
                    o.pos = advance(o.pos, bar)
            last_close[k] = bar.close

        pf = portfolio()
        was_halted = state.drawdown_halted
        state = engine.mark(state, pf.equity_usd, now)
        res.halts += int(state.drawdown_halted and not was_halted)
        res.equity.append((ts, pf.equity_usd))

        for k, p in enumerate(prepared):  # entry decisions at bar close
            i = idx[k].get(ts)
            if i is None or k in open_ or k in pending:
                continue
            st = ReflexState(
                p.hist.token, now, p.feats[i], p.regimes[i], p.bars[i], True, pf.equity_usd, None
            )
            d = _entry_decision(entry_reflex, st, mode, rng, random_entry_prob)
            if d is None:
                continue
            res.entries_proposed += 1
            mq = MarketQuote(
                token=p.hist.token,
                pool_liquidity_usd=p.hist.liquidity_usd,
                est_slippage_bps=p.cost_bps,
                observed_at=now,
            )
            v = engine.evaluate(d, pf, state, mq, now)
            if v.approved:
                pending[k] = v.size_usd
                # An approved entry counts toward caps for the rest of this bar, as
                # it would live (the trader fills each order before the next one).
                pf = Portfolio(
                    equity_usd=pf.equity_usd,
                    positions_usd={**pf.positions_usd, p.hist.token: v.size_usd},
                )
            else:
                res.rejections.update(str(r) for r in v.rejections)
    res.cash_end = cash
    res.open_cost_usd = sum(o.size_usd for o in open_.values())
    return res


def _loose_entry(cfg: StrategyConfig) -> StrategyConfig:
    """Random baseline: any bar with complete features in any regime is eligible."""
    loose = cfg.entry.model_copy(
        update={
            "regimes": frozenset(Regime) - {Regime.UNKNOWN},
            "min_volume_ratio": 0.0,
            "min_ret_short_pct": float("-inf"),
            "max_ret_long_pct": float("inf"),
            "max_drawdown_from_high_pct": float("inf"),
        }
    )
    return cfg.model_copy(update={"entry": loose})


def _entry_decision(
    entry_reflex: Reflex,
    st: ReflexState,
    mode: Mode,
    rng: random.Random,
    random_prob: float,
) -> Decision | None:
    if mode is Mode.RANDOM and (not is_complete(st.features) or rng.random() >= random_prob):
        return None
    d = entry_reflex.decide(st).decision
    if d.action is not Action.BUY:
        return None
    if mode is not Mode.MODEL:
        d = d.model_copy(update={"confidence": 1.0, "calibrated": True})
    return d
