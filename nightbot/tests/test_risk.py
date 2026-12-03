"""Page 12 Risk Manager: risk never over the caps, kill switch under 3 s, 0.9-correlated coins count as one."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agents.base import Ctx, Vote
from agents.chart import Bar
from agents.risk import (
    Account,
    DeskState,
    KillSwitch,
    OpenPos,
    RiskManager,
    RiskRules,
    correlation,
    risk_table,
    size,
    streak_mult,
    week_check,
)
from conftest import T0
from core.config import Config


def rules(cfg: Config) -> RiskRules:
    return RiskRules.from_config(cfg)


def uncapped(cfg: Config) -> RiskRules:
    """The 12% position cap binds before 0.8% risk whenever the stop is under 6.7% (always, since stops over 6%
    are vetoed). Tests of the risk formula itself lift it; the property test keeps every real cap."""
    return replace(rules(cfg), max_pos_pct=100)


def sized(cfg: Config, acct: Account, *, price: float = 100.0, atr: float = 2.0, regime: str = "TREND",
          fee: float = 0.0, slip: float = 0.0, corr: dict[str, float | None] | None = None, coin: str = "XYZ",
          capped: bool = False) -> Any:
    return size(coin, price, atr, acct, regime=regime, session_mult=1.0, fee_pct=fee, slip_pct=slip,
                corr=corr or {}, r=rules(cfg) if capped else uncapped(cfg))


def test_property_random_equities_and_atrs_never_risk_over_the_cap(cfg: Config) -> None:
    r, rng = rules(cfg), random.Random(12)
    for _ in range(5000):
        eq = 10 ** rng.uniform(2, 6)
        price = 10 ** rng.uniform(-3, 5)
        atr = price * rng.uniform(0.0005, 0.08)
        fee, slip = rng.uniform(0, 0.4), rng.uniform(0, 0.3)
        n_open = rng.randint(0, 2)
        pos = tuple(OpenPos(f"P{i}", eq * 0.004 / price / 0.02, price, price * 0.98) for i in range(n_open))
        cash = eq - sum(p.qty * p.entry for p in pos)
        acct = Account(cash, pos, equity_night_start=eq, results=tuple(rng.choice([-1, 1]) for _ in range(5)))
        s = size("XYZ", price, atr, acct, regime=rng.choice(["TREND", "CHOP", "RISK-OFF"]),
                 session_mult=rng.choice([0.5, 1.0]), fee_pct=fee, slip_pct=slip, corr={}, r=r)
        e = acct.equity
        assert s.risk_usd <= e * r.risk_pct / 100 * (1 + 1e-9)                          # per trade
        assert acct.open_risk_usd + s.risk_usd <= e * r.max_open_risk / 100 * (1 + 1e-9) + 1e-9   # all open
        assert s.size_usd <= e * r.max_pos_pct / 100 * (1 + 1e-9)                       # position cap
        assert acct.cash_usd - s.size_usd >= e * r.reserve_pct / 100 * (1 - 1e-9) or s.size_usd == 0   # reserve
        assert s.qty >= 0 and s.stop < price


def test_fees_and_slippage_are_inside_the_risk(cfg: Config) -> None:
    """An $80 risk with $9 of costs is an $89 risk, sized down to $80."""
    acct = Account(10_000, equity_night_start=10_000)
    no_cost = sized(cfg, acct, price=100, atr=2.5)
    with_cost = sized(cfg, acct, price=100, atr=2.5, fee=0.1, slip=0.05)
    assert no_cost.risk_usd == pytest.approx(80) and with_cost.risk_usd == pytest.approx(80)
    assert with_cost.qty < no_cost.qty
    stop_part = with_cost.qty * 1.2 * 2.5
    assert stop_part + with_cost.qty * 100 * 0.3 / 100 == pytest.approx(80)


def test_two_09_correlated_coins_count_as_one(cfg: Config) -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.01, 720)
    a = {T0 - timedelta(hours=i): float(x) for i, x in enumerate(base)}
    b = {t: x * 0.9 + float(rng.normal(0, 0.01 * np.sqrt(1 - 0.81) / 0.9)) * 0.9 for t, x in a.items()}
    rho = correlation(a, b)
    assert rho is not None and rho == pytest.approx(0.9, abs=0.03)
    r = rules(cfg)
    eq = 10_000
    held = OpenPos("AAA", eq * 0.005 / 2.4, 100, 97.6)                  # uses 0.5% of the 0.8% one-position risk
    acct = Account(eq - held.qty * 100, (held,), {"AAA": 100}, equity_night_start=eq)
    alone = sized(cfg, acct, corr={"AAA": 0.2})
    twin = sized(cfg, acct, corr={"AAA": rho})
    assert alone.risk_usd == pytest.approx(80) and twin.group == ("AAA",)
    assert held.risk_usd + twin.risk_usd == pytest.approx(eq * r.risk_pct / 100)       # one position's risk
    assert "counts as 1 position" in twin.resized
    full = replace(acct, positions=(held, replace(held, coin="BBB"), replace(held, coin="CCC")))
    assert any("3 open positions" in v for v in sized(cfg, full, corr={"AAA": 0.1}).vetoes)
    assert not any("open positions" in v for v in sized(cfg, full, corr={"AAA": 0.95}).vetoes)


def test_open_risk_cap_resizes_like_the_page(cfg: Config) -> None:
    """open risk 1.3% -> 2.1%? NO -> resize so the total stays at 2%."""
    eq = 10_000
    pos = (OpenPos("A", 1, 100, 100 - 65), OpenPos("B", 1, 100, 100 - 65))           # 1.3% open
    acct = Account(eq - 200, pos, equity_night_start=eq)
    s = sized(cfg, acct)
    assert "open risk 1.3% -> 2.1%? NO -> resize to $" in s.resized
    assert acct.open_risk_usd + s.risk_usd == pytest.approx(eq * 0.02)


@pytest.mark.parametrize(("change", "why"), [
    ({"atr": 0.3}, "too tight"),
    ({"atr": 6.0}, "too wide"),
    ({"fee": 0.4}, "fees + slippage"),
    ({"acct": {"exchange_ok": "XYZ-USD cancel only"}}, "exchange not normal"),
    ({"acct": {"api_errors": 4}}, "API errors"),
    ({"acct": {"balance_exchange": 9_800, "balance_db": 10_000}}, "balance differs"),
    ({"acct": {"night_loss_hit": True}}, "night loss limit"),
])
def test_each_veto_alone_stops_the_trade(cfg: Config, change: dict[str, Any], why: str) -> None:
    acct = replace(Account(10_000, equity_night_start=10_000), **change.pop("acct", {}))
    s = sized(cfg, acct, **change)
    assert not s.ok and any(why in v for v in s.vetoes), s.vetoes


def test_regime_and_streak_multipliers(cfg: Config) -> None:
    r = rules(cfg)
    acct = Account(10_000, equity_night_start=10_000)
    assert sized(cfg, acct, regime="CHOP").risk_usd == pytest.approx(80 * 0.6)
    off = sized(cfg, acct, regime="RISK-OFF")
    assert not off.ok and off.qty == 0
    assert streak_mult([-1, -1], r) == 1.0 and streak_mult([-1, -1, -1], r) == 0.5
    assert streak_mult([-1, -1, -1, 1], r) == 0.5 and streak_mult([-1, -1, -1, 1, 1], r) == 1.0
    assert sized(cfg, replace(acct, results=(-1, -1, -1))).risk_usd == pytest.approx(40)


def test_12pct_cap_binds_before_08pct_risk(cfg: Config) -> None:
    """FROM THE PAGES: 12% x the widest allowed stop (6%) = 0.72% of equity, so 0.8% is never reached."""
    acct = Account(10_000, equity_night_start=10_000)
    s = sized(cfg, acct, atr=2.0, capped=True)                                   # stop 2.4%
    assert s.size_usd == pytest.approx(1_200) and s.risk_usd == pytest.approx(28.8) and s.resized.startswith("cap")


def test_never_adds_to_a_position(cfg: Config) -> None:
    acct = Account(9_000, (OpenPos("XYZ", 10, 100, 98),), equity_night_start=10_000)
    assert any("never adds" in v for v in sized(cfg, acct).vetoes)


def test_risk_table_and_week_cut(cfg: Config, tmp_path: Path) -> None:
    r = rules(cfg)
    acct = Account(9_900, (OpenPos("A", 1, 100, 35),), {"A": 210}, equity_night_start=10_000, results=(1, -1))
    table = {row["item"]: (row["now"], row["limit"]) for row in risk_table(acct, r)}
    assert table == {"risk per trade": ("0.8%", "0.8%"), "open risk": ("0.6%", "2%"),
                     "night PnL": ("+1.1%", "-2.5%"), "open positions": (1, 3), "losses in a row": (1, 3)}
    st = DeskState(tmp_path / "desk_state.json")
    assert week_check(st, "2026-W49", -5.0, r) is None and not st.week_cut()
    assert "size x0.5" in (week_check(st, "2026-W49", -6.5, r) or "")
    assert not st.week_ok("2026-W49") and st.week_cut()                       # same week: owner can't lift it
    assert st.week_ok("2026-W50") and not st.week_cut()


class FakeBroker:
    def __init__(self, positions: list[str], delay: float = 0.4) -> None:
        self.positions, self.orders, self.delay = list(positions), 5, delay

    async def cancel_all(self) -> int:
        await asyncio.sleep(self.delay)
        n, self.orders = self.orders, 0
        return n

    async def close_all_market(self) -> list[str]:
        await asyncio.sleep(self.delay)
        out, self.positions = self.positions, []
        return out


def kill(cfg: Config, tmp_path: Path, broker: Any) -> tuple[KillSwitch, list[tuple[str, str]]]:
    pushed: list[tuple[str, str]] = []
    return KillSwitch(rules(cfg), broker, DeskState(tmp_path / "s.json"), lambda k, t: pushed.append((k, t))), pushed


def test_kill_switch_closes_all_fake_positions_under_3s(cfg: Config, tmp_path: Path) -> None:
    broker = FakeBroker(["SOL", "LINK", "NEAR"])
    ks, pushed = kill(cfg, tmp_path, broker)
    assert ks.check(T0, 9_600, 10_000) is None
    reason = ks.check(T0, 9_500, 10_000)
    assert reason == "equity -5.0% from the start of the night (limit -5%)"
    t = time.perf_counter()
    out = asyncio.run(ks.fire(reason, T0))
    took = time.perf_counter() - t
    print(f"\nKILL SWITCH TEST: {reason}; closed {out['closed']}, cancelled {out['cancelled']} orders "
          f"in {took:.2f} s; state {ks.state.read()}; push: {pushed[0][1]}")
    assert took < cfg.get("risk.kill_close_max_s") and broker.positions == [] and broker.orders == 0
    assert ks.state.paused() == reason and pushed[0][0] == "problem" and "/resume" in pushed[0][1]
    ks.state.resume()
    assert ks.state.paused() is None


def test_kill_switch_triggers_api_errors_and_flat(cfg: Config, tmp_path: Path) -> None:
    ks, _ = kill(cfg, tmp_path, FakeBroker([]))
    for s in range(4):
        ks.errors.record(T0 + timedelta(seconds=s * 10))
    assert ks.check(T0 + timedelta(seconds=40), 10_000, 10_000) is None
    ks.errors.record(T0 + timedelta(seconds=50))
    assert ks.check(T0 + timedelta(seconds=55), 10_000, 10_000) == "5 API errors in 1 min"
    ks2, _ = kill(cfg, tmp_path, FakeBroker([]))
    ks2.flat_asked = True
    assert ks2.check(T0, 10_000, 10_000) == "/flat from the owner"


def test_slow_broker_still_pauses_and_says_so(cfg: Config, tmp_path: Path) -> None:
    ks, pushed = kill(cfg, tmp_path, FakeBroker(["SOL"], delay=5))
    out = asyncio.run(ks.fire("/flat from the owner", T0))
    assert "error" in out and ks.state.paused() and "ERROR" in pushed[0][1]


def bars15(n: int = 40, rng_pct: float = 2.0) -> list[Bar]:
    return [Bar(T0 - timedelta(minutes=15 * (n - i)), 100, 100 + rng_pct / 2, 100 - rng_pct / 2, 100, 1)
            for i in range(n)]


def test_agent_vote_and_formula(cfg: Config) -> None:
    acct = Account(10_000, equity_night_start=10_000)
    flow = Vote("05 Flow", "XYZ", "buy", 0.7, False, ("f",), 0.0, levels={"slip_est_pct": 0.05})
    v = RiskManager(uncapped(cfg)).run(Ctx("XYZ", T0, {"account": acct, "bars": {"15m": bars15()}, "price": 100.0,
                                                    "regime": "TREND", "fee_pct": 0.05, "order_style": "maker",
                                                    "votes": (flow,)}))
    assert not v.veto and v.score == 1.0 and v.reasons[0].startswith("OK size $")
    assert "risk_usd = 10,000.00 x 0.8% x regime 1 x streak 1 x session 1 = 80.00" in v.levels["formula"]
    assert v.levels["risk_usd"] == pytest.approx(80, abs=0.01)
    missing = RiskManager(rules(cfg)).run(Ctx("XYZ", T0, {"account": acct}))
    assert missing.veto and missing.score == 0.0


def test_loop_fires_the_kill_switch_once_and_stays_paused(cfg: Config, tmp_path: Path) -> None:
    from core import db  # noqa: PLC0415
    from core.bus import Bus  # noqa: PLC0415
    from core.clock import ReplayClock  # noqa: PLC0415
    from core.loop import LoopSettings, NightLoop, idle_components  # noqa: PLC0415
    from core.night import Calendar  # noqa: PLC0415

    broker = FakeBroker(["SOL"], delay=0.01)
    ks, pushed = kill(cfg, tmp_path, broker)
    comps = idle_components(10_000.0, lambda coin, now: False)
    equity = {"now": 10_000.0}
    comps.equity = lambda: equity["now"]
    comps.flatten, comps.paused = ks.fire, ks.state.paused
    con = db.connect(":memory:")
    loop = NightLoop(ReplayClock(T0), Calendar.from_config(cfg), LoopSettings.from_config(cfg), comps, con, Bus(),
                     cfg, tmp_path / "hb.json")
    comps.kill = lambda now: ks.check(now, equity["now"], loop.st.equity_start if loop.st else equity["now"])
    loop.start_night(T0)
    assert loop.st is not None
    asyncio.run(loop.kill_switch(T0))
    assert loop.st.block is None
    equity["now"] = 9_400.0
    asyncio.run(loop.kill_switch(T0))
    asyncio.run(loop.kill_switch(T0 + timedelta(seconds=1)))                 # fires once, not every tick
    assert broker.positions == [] and len(pushed) == 1 and (loop.st.block or "").startswith("kill switch")
    assert con.execute("SELECT COUNT(*) FROM journal WHERE kind='kill_switch'").fetchone() == (1,)
    loop.start_night(T0 + timedelta(days=1))                                # next night: still PAUSED
    asyncio.run(loop.kill_switch(T0 + timedelta(days=1)))
    assert loop.st is not None and (loop.st.block or "").startswith("PAUSED")
