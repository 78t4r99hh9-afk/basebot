"""Page 13 Chief: a Risk veto blocks even 1.0, weights stay 0.5-1.5 for 100 weeks, every row has a config hash."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from agents.base import Vote
from agents.chief import (
    VOTERS,
    Chief,
    ChiefRules,
    Weights,
    chat_line,
    effective,
    exit_share,
    exit_signals,
    weekly_weights,
)
from conftest import T0
from core.config import Config
from core.loop import RegimeReading

TREND = RegimeReading("TREND", ("btc above ema",))
NAMES = {"03": "03 Whale", "04": "04 Chart", "05": "05 Flow", "06": "06 Forecast", "07": "07 Sentiment",
         "08": "08 Debate", "09": "09 Risk"}


def rules(cfg: Config, **kw: Any) -> ChiefRules:
    return replace(ChiefRules.from_config(cfg), **kw)


def chief(cfg: Config, tmp_path: Path, **kw: Any) -> Chief:
    r = rules(cfg, **kw)
    return Chief(r, Weights(tmp_path / "w.json", r))


def votes(scores: dict[str, float] | float = 0.9, *, veto: str | None = None, size: float = 1000.0,
          drop: str | None = None, grade: str | None = "A") -> list[Vote]:
    s = scores if isinstance(scores, dict) else dict.fromkeys(VOTERS, scores)
    out = []
    for a, name in NAMES.items():
        if a == drop:
            continue
        levels: dict[str, Any] = {}
        if a == "09":
            levels = {"size_usd": size, "stop_pct": 4.1}
        if a == "04" and grade:
            levels = {"grade": grade}
        out.append(Vote(name, "XYZ", "buy", 1.0 if a == "09" else s.get(a, 0.9), a == veto,
                        (f"{name} reason",), 0.0, levels=levels))
    return out


def test_one_risk_veto_blocks_any_score_even_1(cfg: Config, tmp_path: Path) -> None:
    d = chief(cfg, tmp_path, override_on=True).decide("XYZ", votes(1.0, veto="09"), TREND, T0)
    assert d.action == "SKIP" and d.why.startswith("Risk veto")


def test_regime_veto_no_exceptions(cfg: Config, tmp_path: Path) -> None:
    d = chief(cfg, tmp_path, override_on=True).decide("XYZ", votes(1.0), RegimeReading("RISK-OFF", ("x",)), T0)
    assert d.action == "SKIP" and d.why.startswith("Regime veto")


def test_other_veto_blocks_unless_override_is_on(cfg: Config, tmp_path: Path) -> None:
    off = chief(cfg, tmp_path).decide("XYZ", votes(0.9, veto="05"), TREND, T0)
    assert off.action == "SKIP" and off.why.startswith("Flow veto")
    on = chief(cfg, tmp_path, override_on=True).decide("XYZ", votes(0.9, veto="05"), TREND, T0)
    assert on.action == "BUY"
    weak = chief(cfg, tmp_path, override_on=True).decide("XYZ", votes(0.8, veto="05"), TREND, T0)
    assert weak.action == "SKIP"                                          # nobody over 0.85


def test_missing_vote_is_no(cfg: Config, tmp_path: Path) -> None:
    d = chief(cfg, tmp_path).decide("XYZ", votes(1.0, drop="08"), TREND, T0)
    assert d.action == "SKIP" and "missing vote: 08" in d.why


@pytest.mark.parametrize(("score", "action", "size"), [(0.9, "BUY", 1000.0), (0.75, "BUY", 700.0),
                                                       (0.65, "WATCH", 0.0), (0.5, "SKIP", 0.0)])
def test_confidence_bands(cfg: Config, tmp_path: Path, score: float, action: str, size: float) -> None:
    s = dict.fromkeys(VOTERS, score)
    d = chief(cfg, tmp_path).decide("XYZ", votes(s), TREND, T0)
    assert d.action == action and d.size_usd == pytest.approx(size)


def test_needs_5_of_6_over_05(cfg: Config, tmp_path: Path) -> None:
    s = {"03": 1.0, "04": 1.0, "05": 1.0, "06": 0.4, "07": 1.0, "08": 0.45}       # wscore high, only 4 over
    d = chief(cfg, tmp_path).decide("XYZ", votes(s), TREND, T0)
    assert d.action != "BUY"


def test_skip_names_first_veto_or_lowest(cfg: Config, tmp_path: Path) -> None:
    low = dict.fromkeys(VOTERS, 0.4) | {"06": 0.1}
    d = chief(cfg, tmp_path).decide("XYZ", votes(low), TREND, T0)
    assert d.why.endswith("lowest Forecast: 06 Forecast reason")
    assert chat_line(d).startswith("CHIEF SKIP XYZ | 0.")


def test_watch_crosses_to_buy_then_cooldown_after_a_skip(cfg: Config, tmp_path: Path) -> None:
    c = chief(cfg, tmp_path)
    assert c.decide("XYZ", votes(0.65), TREND, T0).action == "WATCH"
    assert c.decide("XYZ", votes(0.72), TREND, T0 + timedelta(minutes=5)).action == "BUY"
    assert c.decide("ABC", votes(0.65), TREND, T0).action == "WATCH"
    gave_up = c.decide("ABC", votes(0.65), TREND, T0 + timedelta(minutes=15))
    assert gave_up.action == "SKIP" and "never crossed" in gave_up.why
    blocked = c.decide("ABC", votes(0.95), TREND, T0 + timedelta(minutes=20))
    assert blocked.action == "SKIP" and "no trade for" in blocked.why
    assert c.decide("ABC", votes(0.95), TREND, T0 + timedelta(minutes=31)).action == "BUY"


def test_no_setup_skips_do_not_start_the_cooldown(cfg: Config, tmp_path: Path) -> None:
    c = chief(cfg, tmp_path)
    c.decide("XYZ", votes(0.3, grade=None), TREND, T0)
    assert c.decide("XYZ", votes(0.9), TREND, T0 + timedelta(minutes=1)).action == "BUY"


def test_weights_stay_inside_05_15_after_100_fake_weeks(cfg: Config) -> None:
    r, rng = rules(cfg), random.Random(13)
    w = dict.fromkeys(VOTERS, 1.0)
    for _ in range(100):
        prec = {a: rng.choice([None, rng.random(), 0.0, 1.0]) for a in VOTERS}
        new = weekly_weights(w, prec, r)
        assert all(abs(new[a] - w[a]) <= r.w_step + 1e-9 for a in VOTERS)
        assert all(r.w_min <= x <= r.w_max for x in new.values())
        w = new


def test_new_weights_are_a_suggestion_until_ok_weights(cfg: Config, tmp_path: Path) -> None:
    r = rules(cfg)
    store = Weights(tmp_path / "w.json", r)
    store.suggest({"04": 0.9})
    assert store.live()["04"] == 1.0
    assert store.ok_weights() and store.live()["04"] == 1.15 and not store.ok_weights()


def test_sentiment_is_clamped_to_10pct(cfg: Config) -> None:
    w = effective(dict.fromkeys(VOTERS, 1.0), rules(cfg))
    assert w["07"] / sum(w.values()) == pytest.approx(0.10)


def test_exits_half_on_one_signal_all_on_two(cfg: Config) -> None:
    r = rules(cfg)
    one = exit_signals("XYZ", dump=True, regime="TREND", prev_regime="TREND", p_win=0.6, r=r)
    two = exit_signals("XYZ", dump=False, regime="RISK-OFF", prev_regime="CHOP", p_win=0.4, r=r)
    assert exit_share(one, r) == 0.5 and exit_share(two, r) == 1.0 and exit_share([], r) == 0.0


def test_one_coin_one_brain(cfg: Config, tmp_path: Path) -> None:
    c = chief(cfg, tmp_path)
    c.locks["XYZ"] = lock = __import__("threading").Lock()
    lock.acquire()
    assert c.decide("XYZ", votes(0.9), TREND, T0).why.startswith("busy")
    lock.release()
    assert c.decide("XYZ", votes(0.9), TREND, T0).action == "BUY"


def test_every_decision_row_has_a_config_hash(cfg: Config, tmp_path: Path) -> None:
    import asyncio  # noqa: PLC0415

    from agents.base import Agent, Ctx  # noqa: PLC0415
    from core import db  # noqa: PLC0415
    from core.bus import Bus  # noqa: PLC0415
    from core.clock import ReplayClock  # noqa: PLC0415
    from core.loop import LoopSettings, NightLoop, idle_components  # noqa: PLC0415
    from core.night import Calendar  # noqa: PLC0415

    class Fixed(Agent):
        def __init__(self, v: Vote) -> None:
            self.name, self.v = v.agent, v

        def run(self, ctx: Ctx) -> Vote:
            return replace(self.v, coin=ctx.coin)

    c = chief(cfg, tmp_path)
    comps = idle_components(10_000.0, lambda coin, now: False)
    comps.agents = tuple(Fixed(v) for v in votes(0.9))
    comps.chief = c.decide
    comps.regime = lambda now: TREND
    comps.scanner = lambda now: ["XYZ", "ABC"]
    con = db.connect(":memory:")
    night = T0 + timedelta(hours=1)
    loop = NightLoop(ReplayClock(night), Calendar.from_config(cfg), LoopSettings.from_config(cfg), comps, con, Bus(),
                     cfg, tmp_path / "hb.json")
    loop.start_night(night)
    asyncio.run(loop.tick(night))
    rows = con.execute("SELECT coin, action, config_hash, votes FROM decisions").fetchall()
    assert len(rows) == 2 and all(r[2] == cfg.hash for r in rows) and all(r[1] == "BUY" for r in rows)
    assert all(len(__import__("json").loads(r[3])) == 7 for r in rows)
