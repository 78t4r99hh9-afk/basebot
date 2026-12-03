"""Page 5 Regime tests: states, the 2-readings rule, RISK-OFF wins ties, missing data = RISK-OFF."""

from __future__ import annotations

import math
from datetime import timedelta

import pytest

from conftest import T0
from core import db
from core.config import Config
from core.regime import CHOP, RISK_OFF, TREND, Regime, RegimeRules, raw_state

Rows = list[tuple[float, float, float, float]]


@pytest.fixture
def rules(cfg: Config) -> RegimeRules:
    return RegimeRules.from_config(cfg)


def series(n: int, start: float, step_pct: float, wiggle_pct: float) -> Rows:
    """Candles drifting by step_pct per bar, each with a +-wiggle_pct high/low and a gentle wave."""
    out, px = [], start
    for i in range(n):
        o = px
        px = px * (1 + step_pct / 100) * (1 + 0.2 * wiggle_pct / 100 * math.sin(i / 3))
        out.append((o, max(o, px) * (1 + wiggle_pct / 100), min(o, px) * (1 - wiggle_pct / 100), px))
    return out


def test_uptrend_is_trend(rules: RegimeRules) -> None:
    state, reasons, m = raw_state(rules, series(300, 50_000, 0.05, 0.4), series(400, 60_000, 0.01, 0.1))
    assert state == TREND, reasons
    assert "above rising 50-bar 1h EMA" in reasons[1]


def test_tight_range_is_chop(rules: RegimeRules) -> None:
    state, reasons, _ = raw_state(rules, series(300, 50_000, 0.05, 0.4), series(400, 60_000, 0.0, 0.05))
    assert state == CHOP
    assert "range" in reasons[1]


def test_crash_is_risk_off_and_wins_over_chop(rules: RegimeRules) -> None:
    calm = series(300, 50_000, 0.05, 0.4)
    m1 = series(400, 60_000, 0.0, 0.05)
    m1[-1] = (m1[-1][0], m1[-1][1], m1[-1][2] * 0.95, m1[-1][3] * 0.96)   # -4% last minute, range still tight-ish
    state, reasons, _ = raw_state(rules, calm, m1)
    assert state == RISK_OFF and reasons[1] == "drop"


def test_atr_spike_is_risk_off(rules: RegimeRules) -> None:
    c1h = series(300, 50_000, 0.05, 0.3) + series(1, 65_000, 0.0, 8.0)
    assert raw_state(rules, c1h, series(400, 60_000, 0.01, 0.1))[0] == RISK_OFF


def test_missing_history_is_risk_off(rules: RegimeRules) -> None:
    state, reasons, _ = raw_state(rules, series(20, 1, 0, 1), series(20, 1, 0, 1))
    assert state == RISK_OFF and "not enough BTC history" in reasons[0]


def test_fake_crash_flips_in_two_readings_not_one(rules: RegimeRules) -> None:
    r = Regime(rules, state=TREND)
    assert r.update(RISK_OFF, ["crash"], T0).state == TREND                     # one spike is not a regime
    assert r.update(TREND, ["back"], T0 + timedelta(minutes=15)).state == TREND
    assert r.update(RISK_OFF, ["crash"], T0 + timedelta(minutes=30)).state == TREND
    reading = r.update(RISK_OFF, ["crash"], T0 + timedelta(minutes=45))
    assert reading.state == RISK_OFF and reading.reasons[0] == "RISK-OFF (2/2)"


def test_starts_risk_off_and_warm_start_uses_history(cfg: Config, rules: RegimeRules) -> None:
    con = db.connect(":memory:")
    now = T0
    c1h, c1m = series(300, 50_000, 0.05, 0.4), series(500, 60_000, 0.01, 0.1)
    db.upsert_candles(con, [{"coin": "BTC", "tf": "1h", "ts": now - timedelta(hours=300 - i), "o": o, "h": h,
                             "l": low, "c": c, "v": 1, "source": "t"} for i, (o, h, low, c) in enumerate(c1h)])
    db.upsert_candles(con, [{"coin": "BTC", "tf": "1m", "ts": now - timedelta(minutes=500 - i), "o": o, "h": h,
                             "l": low, "c": c, "v": 1, "source": "t"} for i, (o, h, low, c) in enumerate(c1m)])
    r = Regime(rules)
    assert r.state == RISK_OFF
    reading = r.warm_start(con, now, timedelta(minutes=15))
    assert reading.state == TREND and reading.reasons[0] == "TREND (2/2)"
