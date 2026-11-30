from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from basebot.config import (
    Regime,
    load_data_config,
    load_execution_config,
    load_risk_config,
    load_runner_config,
    load_strategy_config,
)
from basebot.constants import SEL_GET_RESERVES
from basebot.data.safety import merge
from basebot.data.sources import SafetyPart
from basebot.data.wiring import build_stack
from basebot.execution.ledger import FillRecord, Ledger
from basebot.execution.wiring import build_trader
from basebot.reflex.features import FEATURE_NAMES
from basebot.reflex.model import CalibrationArtifact
from basebot.research.dataset import Samples
from basebot.research.fit import fit
from basebot.runner.loop import Runner
from basebot.runner.nightly import Nightly
from basebot.runner.ops import HALT_ENTRIES, KILL, Alerts, Level, Switches
from basebot.types import Action
from basebot.universe import Selection, Tradable
from tests.conftest import REPO
from tests.fakes import MEME, POOL_V2, WETH, FakeChain, FakeClock, ret, standard_contracts

RISK = load_risk_config(REPO / "config/risk.yaml")
DATA = load_data_config(REPO / "config/data.yaml")
EX = load_execution_config(REPO / "config/execution.yaml")
BASE = load_strategy_config(REPO / "config/strategy.yaml")
RCFG = load_runner_config(REPO / "config/runner.yaml")
STRAT = BASE.model_copy(
    update={
        "entry": BASE.entry.model_copy(
            update={"regimes": frozenset(Regime) - {Regime.UNKNOWN}, "min_volume_ratio": 0.0}
        )
    }
)
STEP = STRAT.bars.timeframe_minutes * 60
T_NOW = 1_796_040_000 - 1_796_040_000 % STEP + 30  # 30 s into a bar
WETH_USD = 3000.0
R0 = 5_000 * 10**18  # MEME reserve; WETH reserve sets the price


class Market:
    """Fake DexScreener + GeckoTerminal + Base RPC that agree on one price."""

    def __init__(self, clk: FakeClock) -> None:
        self.clk = clk
        self.chain = FakeChain(standard_contracts())
        self.weth_per_meme = 0.2
        self.dex_delay = 0.0
        self.set_price(0.2)

    def set_price(self, weth_per_meme: float) -> None:
        self.weth_per_meme = weth_per_meme
        r1 = int(R0 * weth_per_meme)
        self.chain.contracts[(POOL_V2, SEL_GET_RESERVES)] = ret(R0, r1, 0)

    @property
    def usd(self) -> float:
        return self.weth_per_meme * WETH_USD

    def warmup(self) -> list[list[float]]:
        last = (T_NOW // STEP) * STEP - STEP
        n = 400
        out = []
        for i in range(n):
            px = self.usd * math.exp(-0.0005 * (n - 1 - i))
            out.append([last - (n - 1 - i) * STEP, px, px * 1.001, px * 0.999, px, 5_000.0])
        return out[::-1]  # newest first, like the API

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        if "/ohlcv/" in url:
            return {"data": {"attributes": {"ohlcv_list": self.warmup()}}}
        if "/latest/dex/pairs/" in url:
            self.clk.advance(self.dex_delay)
            return {
                "pairs": [
                    {
                        "chainId": "base",
                        "dexId": "uniswap",
                        "pairAddress": POOL_V2,
                        "baseToken": {"address": MEME, "symbol": "MEME"},
                        "quoteToken": {"address": WETH, "symbol": "WETH"},
                        "priceUsd": str(self.usd),
                        "priceNative": str(self.weth_per_meme),
                        "liquidity": {"usd": 2_000_000},
                        "volume": {"h24": 500_000, "m5": 4_000},
                        "txns": {"h1": {"buys": 40, "sells": 30}},
                        "pairCreatedAt": (T_NOW - 30 * 86_400) * 1000,
                    }
                ]
            }
        raise AssertionError(f"unexpected GET {url}")

    def post_json(self, url: str, body: Any) -> Any:
        return self.chain.post_json(url, body)


def _artifact(created: datetime) -> CalibrationArtifact:
    rng = np.random.default_rng(1)
    n = 6000
    x = rng.standard_normal((n, len(FEATURE_NAMES)))
    y = (rng.random(n) < 1 / (1 + np.exp(-(3 * x[:, 0] - 0.3)))).astype(float)
    ts = 1_700_000_000 + np.arange(n, dtype=np.int64) * STEP
    s = Samples(ts, ts + STEP, np.zeros(n, dtype=np.int64), x, y, np.where(y > 0, 0.05, -0.04))
    art = fit(s, 1, STRAT, RISK)
    return art.model_copy(
        update={"iso_bounds": [float("inf")], "iso_probs": [0.95], "created_at": created}
    )


class Env:
    def __init__(self, tmp: Path, confident: bool = True) -> None:
        self.clk = FakeClock(datetime.fromtimestamp(T_NOW, UTC))
        self.market = Market(self.clk)
        self.stack = build_stack(DATA, RISK, self.market, self.clk, sleep=self.clk.advance)
        infos, errs = self.stack.rpc.describe_many([POOL_V2])
        assert not errs
        self.stack.snapshots.infos.update(infos)
        self.stack.snapshots.created_at[POOL_V2] = self.clk.now() - timedelta(days=30)
        snap = self.stack.snapshots.build([POOL_V2]).snapshots[POOL_V2]
        assert snap.complete, snap.issues
        self.sel = Selection(1, 1, [Tradable(POOL_V2, infos[POOL_V2], snap)])
        self.ledger = Ledger.open(tmp / "paper.sqlite", RISK.starting_equity_paper, self.clk.now())
        self.trader = build_trader(self.stack, RISK, EX, self.ledger, self.clk)
        good = SafetyPart(
            source="goplus",
            buy_tax_pct=0.0,
            sell_tax_pct=0.0,
            top10_holder_pct=10.0,
            owner_pct=0.0,
            creator_pct=0.0,
            holder_count=5000,
        )
        self.stack.safety._cache[MEME] = merge(
            MEME, [good, SafetyPart(source="honeypot.is")], self.clk
        )
        cfg = RCFG.model_copy(update={"control_dir": str(tmp), "health_file": str(tmp / "h.json")})
        strat = STRAT.model_copy(
            update={
                "research": STRAT.research.model_copy(
                    update={"artifact_path": str(tmp / "cal.json")}
                )
            }
        )
        if confident:
            _artifact(self.clk.now()).save(tmp / "cal.json")
        self.posted: list[dict[str, Any]] = []
        self.alerts = Alerts(cfg.alerts, self.clk.now)
        self.switches = Switches(cfg)
        self.runner = Runner(
            risk=RISK,
            data=DATA,
            ex=EX,
            strat=strat,
            cfg=cfg,
            stack=self.stack,
            trader=self.trader,
            clock=self.clk,
            switches=self.switches,
            alerts=self.alerts,
            sleep=self.clk.advance,
            select=lambda *a, **k: self.sel,
        )
        self.health = tmp / "h.json"

    def next_bar(self) -> None:
        self.clk.advance(STEP)

    def open_position(self, usd: float = 100.0) -> None:
        qty = usd / self.market.usd
        self.ledger.apply_fill(
            FillRecord(
                ts=self.clk.now(),
                token=MEME,
                pool=POOL_V2,
                side="buy",
                qty=qty,
                cash_delta_usd=-usd,
                notional_usd=usd,
                realized_pnl_usd=None,
                gas_usd=0.0,
                fee_bps=30,
                impact_bps=0,
                tax_bps=0,
                haircut_bps=70,
                total_cost_bps=100,
                out_sim=qty,
                out_credited=qty,
                block=1,
                reason_code="momentum_entry",
                confidence=0.9,
            ),
            mark_usd=self.market.usd,
        )


def test_tick_builds_bars_and_writes_health(tmp_path: Path) -> None:
    e = Env(tmp_path)
    r = e.runner.tick()
    assert r.pools == 1 and r.complete == 1 and not r.errors
    h = json.loads(e.health.read_text())
    assert h["mode"] == "paper" and h["pools"] == 1 and h["calibration_problems"] == []
    assert h["regimes"]["MEME"] in {str(x) for x in Regime}


def test_entry_on_bar_close_through_the_full_order_path(tmp_path: Path) -> None:
    e = Env(tmp_path)
    first = e.runner.tick()
    assert not first.outcomes  # entries only when a bar closes
    e.next_bar()
    r = e.runner.tick()
    assert r.closed_bars == 1
    buys = [o for o in r.outcomes if o.decision.action is Action.BUY]
    assert buys and buys[0].filled, [o.reasons for o in r.outcomes]
    assert MEME in e.ledger.positions()


def test_uncalibrated_never_buys(tmp_path: Path) -> None:
    e = Env(tmp_path, confident=False)
    e.runner.tick()
    e.next_bar()
    r = e.runner.tick()
    assert all(not o.filled for o in r.outcomes)
    assert any("uncalibrated_confidence" in o.reasons for o in r.outcomes)


def test_halt_entries_blocks_buys_but_exits_still_run(tmp_path: Path) -> None:
    e = Env(tmp_path)
    e.switches.set(HALT_ENTRIES, "test", e.clk.now())
    e.runner.tick()
    e.next_bar()
    r = e.runner.tick()
    assert not [o for o in r.outcomes if o.decision.action is Action.BUY]
    e.open_position()
    e.market.set_price(0.2 * 0.9)  # -10%: through the stop
    e.clk.advance(5)
    r2 = e.runner.tick()
    sells = [o for o in r2.outcomes if o.decision.action is Action.SELL]
    assert sells and sells[0].filled, [o.reasons for o in r2.outcomes]
    assert MEME not in e.ledger.positions()


def test_exit_runs_even_when_the_snapshot_is_over_budget(tmp_path: Path) -> None:
    e = Env(tmp_path)
    e.runner.tick()
    e.open_position()
    e.market.set_price(0.2 * 0.9)
    e.market.dex_delay = DATA.snapshot.latency_budget_ms / 1000 + 0.2
    r = e.runner.tick()
    sells = [o for o in r.outcomes if o.decision.action is Action.SELL]
    assert sells and sells[0].filled, [o.reasons for o in r.outcomes]
    assert e.runner.over_budget_ticks == 1


def test_kill_switch_stops_the_loop(tmp_path: Path) -> None:
    e = Env(tmp_path)
    e.switches.set(KILL, "test", e.clk.now())
    assert e.runner.tick().killed
    assert e.runner.run(max_ticks=10) == 0
    assert e.switches.entries_halted()  # kill implies no entries
    assert e.switches.clear(KILL) and not e.switches.killed()


def test_blind_position_alerts(tmp_path: Path) -> None:
    e = Env(tmp_path)
    e.runner.tick()
    e.open_position()
    e.sel = Selection(0, 0, [])  # universe drops the pool ...
    e.runner.last_discovery = None
    e.runner.tick()
    assert POOL_V2 in e.runner.pools  # ... but the held pool stays watched
    e.market.chain.contracts.pop((POOL_V2, SEL_GET_RESERVES))  # and now its data is gone
    e.runner.tick()
    assert any(a["key"] == f"blind:{MEME}" for a in e.alerts.sent)


def test_drawdown_alert_once(tmp_path: Path) -> None:
    e = Env(tmp_path)
    e.runner.tick()
    e.ledger.conn.execute("UPDATE meta SET value='8000' WHERE key='cash_usd'")
    e.runner.tick()
    e.runner.tick()
    assert [a["key"] for a in e.alerts.sent].count("drawdown_halt") == 1
    assert json.loads(e.health.read_text())["drawdown_halted"]


def test_run_survives_a_bad_tick(tmp_path: Path) -> None:
    e = Env(tmp_path)
    calls = {"n": 0}

    def flaky(*a: Any, **k: Any) -> Selection:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return e.sel

    e.runner.select = flaky
    assert e.runner.run(max_ticks=3) == 3
    assert any(a["key"] == "tick_exception" for a in e.alerts.sent)


def test_artifact_hot_reload(tmp_path: Path) -> None:
    e = Env(tmp_path, confident=False)
    e.runner.tick()
    assert e.runner.reflex.calibration_problems(e.clk.now()) == ["no_calibration"]
    _artifact(e.clk.now()).save(tmp_path / "cal.json")
    assert e.runner.reload_artifact()
    assert e.runner.reflex.calibration_problems(e.clk.now()) == []
    assert not e.runner.reload_artifact()  # unchanged file: no reload


# ---- alerts -----------------------------------------------------------------------------


def test_alert_cooldown_and_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    clk = FakeClock(datetime(2026, 11, 30, tzinfo=UTC))
    posted: list[dict[str, Any]] = []
    monkeypatch.setenv(RCFG.alerts.webhook_env, "https://hooks.example/x")
    a = Alerts(RCFG.alerts, clk.now, post=lambda url, body: posted.append(body))
    assert a.raise_("k", Level.WARNING, "m")
    assert not a.raise_("k", Level.WARNING, "m")  # within cooldown
    clk.advance(RCFG.alerts.cooldown_minutes * 60 + 1)
    assert a.raise_("k", Level.WARNING, "m")
    assert len(posted) == 2 and posted[0]["key"] == "k"

    def broken(url: str, body: dict[str, Any]) -> None:
        raise OSError("down")

    b = Alerts(RCFG.alerts, clk.now, post=broken)
    assert b.raise_("x", Level.CRITICAL, "still logged")  # delivery failure is swallowed


# ---- nightly ------------------------------------------------------------------------------


def test_nightly_schedule_persistence_and_failure(tmp_path: Path) -> None:
    clk = FakeClock(datetime(2026, 11, 30, RCFG.nightly_utc_hour - 1, 59, tzinfo=UTC))
    alerts = Alerts(RCFG.alerts, clk.now)
    ran: list[str] = []

    def ok() -> str:
        ran.append("fetch")
        return "fine"

    def bad() -> str:
        ran.append("fit")
        raise ValueError("no data")

    def never() -> str:
        ran.append("review")
        return ""

    state = tmp_path / "nightly.json"
    n = Nightly(RCFG, clk, alerts, [("fetch", ok), ("fit", bad), ("review", never)], state)
    assert not n.due(clk.now())
    clk.advance(120)
    assert n.due(clk.now())
    assert n.maybe_start()
    assert n._thread is not None
    n._thread.join(5)
    assert ran == ["fetch", "fit"]  # the chain stops at the failure
    assert n.status["steps"]["fit"]["ok"] is False
    assert any(a["key"] == "nightly:fit" for a in alerts.sent)
    assert not n.due(clk.now())  # once per UTC day ...
    again = Nightly(RCFG, clk, alerts, [], state)
    assert not again.due(clk.now())  # ... even after a restart
    clk.advance(86_400)
    assert again.due(clk.now())


def test_artifact_with_nan_and_inf_round_trips(tmp_path: Path) -> None:
    art = _artifact(datetime(2026, 11, 30, tzinfo=UTC))
    art = art.model_copy(update={"test": art.test.model_copy(update={"auc": float("nan")})})
    art.save(tmp_path / "a.json")
    back = CalibrationArtifact.load(tmp_path / "a.json")
    assert back is not None and math.isnan(back.test.auc) and back.iso_bounds == [float("inf")]


def test_corrupt_artifact_means_uncalibrated_not_crash(tmp_path: Path) -> None:
    e = Env(tmp_path)
    (tmp_path / "cal.json").write_text("{not json")
    e.runner.tick()
    assert e.runner.reflex.calibration_problems(e.clk.now()) == ["no_calibration"]
    assert any(a["key"] == "calibration_unreadable" for a in e.alerts.sent)
