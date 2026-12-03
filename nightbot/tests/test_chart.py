"""Page 7 Chart Reader: closed candles only, breakout rules, 3 timeframes, retest, grades, false-break memory."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import pytest

from agents.base import Ctx
from agents.chart import (
    Bar,
    Break,
    ChartReader,
    ChartRules,
    FalseBreakStore,
    Series,
    closed,
    grade,
    history,
    magnet,
    vwap,
)
from conftest import T0
from core import data, db
from core.config import Config
from web.chart_card import Card, Fill, svg

START = T0 - timedelta(hours=81)
N_BASE = 4845                       # base ends rising near the top of its 4 h wave, on a 15m boundary


def r_(cfg: Config) -> ChartRules:
    return ChartRules.from_config(cfg)


def base_closes() -> list[tuple[float, float]]:
    """(close, volume) per minute: a 4 h wave of +-2 on a slow uptrend, flat volume."""
    return [(100 + 2 * math.sin(2 * math.pi * t / 240) + t / 2000, 10.0) for t in range(N_BASE)]


def bars_1m(path: Sequence[tuple[float, float]]) -> list[Bar]:
    out, prev = [], path[0][0]
    for t, (c, v) in enumerate(path):
        out.append(Bar(START + timedelta(minutes=t), prev, max(prev, c) + 0.001, min(prev, c) - 0.001, c, v))
        prev = c
    return out


def bars(path: Sequence[tuple[float, float]]) -> dict[str, list[Bar]]:
    m1 = bars_1m(path)
    rows = [b._asdict() for b in m1]
    out: dict[str, list[Bar]] = {"1m_night": [b for b in m1 if b.ts >= T0 - timedelta(hours=4)]}
    for tf in ("5m", "15m", "1h"):
        out[tf] = [Bar(c["ts"], c["o"], c["h"], c["l"], c["c"], c["v"]) for c in data.aggregate(rows, tf, "X")]
    return out


def levels(cfg: Config) -> tuple[float, float]:
    """Resistance and 1h ATR as the agent will see them when the breakout candle closes."""
    b = bars(base_closes())
    tb = START + timedelta(minutes=N_BASE)
    s1h = Series.of("1h", closed(b["1h"], "1h", tb), r_(cfg))
    c15 = closed(b["15m"], "15m", tb)
    a = s1h.atr[-1]
    assert a is not None
    return max(x.h for x in c15[-r_(cfg).res_bars:]), a


def ramp(a: float, b: float, n: int, vol: float) -> list[tuple[float, float]]:
    return [(a + (b - a) * (i + 1) / n, vol) for i in range(n)]


def scenario(cfg: Config, kind: str) -> tuple[dict[str, list[Bar]], datetime]:
    """Base, a 15m breakout candle, then three 5m candles that hold / fail / run away. Returns bars and the
    time just after the last closed candle."""
    res, a = levels(cfg)
    last = base_closes()[-1][0]
    path = base_closes()
    if kind == "fake":                                   # spike to +3 ATR, close at +0.5 ATR, average volume
        path += ramp(last, res + 3 * a, 10, 10) + ramp(res + 3 * a, res + a / 2, 5, 10)
    else:                                                # clean: close +0.6 ATR on 4x volume
        path += ramp(last, res + 0.6 * a, 15, 40)
    top = path[-1][0]
    if kind in ("held", "fake"):
        path += ramp(top, res + 0.005, 3, 2) + ramp(res + 0.005, res + 0.4 * a, 2, 2)
    elif kind == "failed":
        path += ramp(top, res - a / 2, 5, 20)
    elif kind == "expired":
        path += ramp(top, top + a / 10, 15, 10)          # stays up, never comes back to test the level
    n = len(path)
    return bars(path), START + timedelta(minutes=n)


def vote(cfg: Config, b: dict[str, list[Bar]], now: datetime, regime: str = "TREND") -> Any:
    return ChartReader(r_(cfg)).run(Ctx("X", now, {"bars": b, "regime": regime}))


def test_clean_breakout_with_held_retest_is_grade_a(cfg: Config) -> None:
    b, now = scenario(cfg, "held")
    breaks = history("X", b, now, r_(cfg))[0]
    assert breaks[-1].outcome == "held"
    v = vote(cfg, b, now)
    assert v.reasons[0].startswith("grade A close +0.5") and not v.veto   # ATR includes the breakout hour
    assert v.score > cfg.get("chief.agent_over_score")
    assert v.levels["resistance"] == pytest.approx(breaks[-1].level)
    assert v.levels["vwap"] is not None and v.levels["magnet"] is not None


def test_grade_a_allowed_in_chop_b_only_in_trend(cfg: Config) -> None:
    b, now = scenario(cfg, "held")
    assert vote(cfg, b, now, "CHOP").score == vote(cfg, b, now, "TREND").score
    assert vote(cfg, b, now, "RISK-OFF").score <= cfg.get("chief.agent_over_score")
    b, now = scenario(cfg, "pending")                    # breakout closed, no 5m candle yet
    v = vote(cfg, b, now, "TREND")
    assert v.reasons[0].startswith("grade B")
    chop = vote(cfg, b, now, "CHOP")
    assert chop.score <= cfg.get("chief.agent_over_score") and "not allowed in CHOP" in chop.reasons[1]


def test_fake_breakout_big_wick_low_volume_gets_grade_c(cfg: Config) -> None:
    b, now = scenario(cfg, "fake")
    g = graded_last(cfg, b, now)
    assert g.grade == "C" and not g.checks["wick"] and not g.checks["volume"]
    v = vote(cfg, b, now)
    assert v.veto and v.score <= cfg.get("chief.agent_over_score")


def graded_last(cfg: Config, b: dict[str, list[Bar]], now: datetime) -> Any:
    r = r_(cfg)
    breaks, s5, _, s1h = history("X", b, now, r)
    return grade(breaks[-1], breaks[:-1], s1h, r, vw=vwap(b["1m_night"]), mag=magnet(s5.bars[-288:], r.profile_bins))


def test_open_candle_never_changes_a_vote(cfg: Config) -> None:
    b, now = scenario(cfg, "held")
    before = vote(cfg, b, now)
    wild = {tf: [*xs, Bar(now, 1, 999, 0.1, 500, 1e9)] for tf, xs in b.items()}   # starts now: still open
    mid = now + timedelta(seconds=59)
    assert vote(cfg, wild, mid) == vote(cfg, b, mid)
    assert vote(cfg, b, mid).reasons == before.reasons


def test_same_data_same_grade_every_run(cfg: Config) -> None:
    b, now = scenario(cfg, "held")
    runs = [vote(cfg, b, now) for _ in range(3)]
    assert all(v == runs[0] for v in runs)


def test_failed_retest_kills_the_coin_for_2h(cfg: Config) -> None:
    b, now = scenario(cfg, "failed")
    assert history("X", b, now, r_(cfg))[0][-1].outcome == "failed"
    v = vote(cfg, b, now)
    assert v.score == 0.0 and v.reasons[0].startswith("setup killed")


def test_no_pullback_in_3_candles_expires(cfg: Config) -> None:
    b, now = scenario(cfg, "expired")
    assert history("X", b, now, r_(cfg))[0][-1].outcome == "expired"
    assert vote(cfg, b, now).reasons == ("no live breakout",)


def brk(**kw: Any) -> Break:
    base: dict[str, Any] = {"coin": "X", "ts": T0, "level": 100.0, "close": 101.0, "atr1h": 2.0, "strength": 0.5,
                            "vol_ratio": 2.5, "rsi": 65.0, "wick_pct": 10.0, "volume": 600.0, "outcome": "held",
                            "decided": T0 + timedelta(minutes=20), "price": 101.0, "retest_ratio": 0.3}
    return Break(**{**base, **kw})


def trend_1h(cfg: Config) -> Series:
    closes = [90 + i / 10 for i in range(80)]
    return Series.of("1h", [Bar(T0 - timedelta(hours=80 - i), c, c + 1, c - 1, c, 1) for i, c in enumerate(closes)],
                     r_(cfg))


@pytest.mark.parametrize(("change", "fails"), [
    ({"rsi": 78.0}, "rsi"), ({"wick_pct": 40.0}, "wick"), ({"vol_ratio": 1.8}, "volume"),
    ({"price": 95.0}, "above_vwap_ema50")])
def test_each_breakout_rule_can_say_no(cfg: Config, change: dict[str, Any], fails: str) -> None:
    g = grade(brk(**change), [], trend_1h(cfg), r_(cfg), vw=96.0, mag=None)
    assert g.grade == "C" and not g.checks[fails]
    assert g.veto is (fails in ("rsi", "wick"))
    assert grade(brk(), [], trend_1h(cfg), r_(cfg), vw=96.0, mag=None).grade == "A"


def test_magnet_within_1_atr_above_entry_blocks(cfg: Config) -> None:
    near = grade(brk(), [], trend_1h(cfg), r_(cfg), vw=96.0, mag=102.5)          # 0.75 ATR above
    far = grade(brk(), [], trend_1h(cfg), r_(cfg), vw=96.0, mag=104.0)           # 1.5 ATR above
    assert near.grade == "C" and not near.checks["magnet_clear"]
    assert far.grade == "A" and far.parts["room_to_magnet"] == pytest.approx(1.5 / 3)


def test_same_level_failing_twice_in_48h_drops_a_letter(cfg: Config) -> None:
    def fail(h: int, level: float) -> Break:
        ts = T0 - timedelta(hours=h)
        return brk(ts=ts, outcome="failed", decided=ts + timedelta(minutes=20), level=level)

    s = trend_1h(cfg)
    assert grade(brk(), [fail(30, 100.2)], s, r_(cfg), vw=96.0, mag=None).grade == "A"
    assert grade(brk(), [fail(30, 100.2), fail(10, 99.9)], s, r_(cfg), vw=96.0, mag=None).grade == "B"
    assert grade(brk(), [fail(50, 100.2), fail(10, 99.9)], s, r_(cfg), vw=96.0, mag=None).grade == "A"   # > 48 h
    assert grade(brk(), [fail(30, 103.0), fail(10, 99.9)], s, r_(cfg), vw=96.0, mag=None).grade == "A"  # other level


def test_score_formula(cfg: Config) -> None:
    g = grade(brk(), [], trend_1h(cfg), r_(cfg), vw=96.0, mag=None)
    expect = 0.30 * 0.5 + 0.25 * (2.5 - 1) / 2 + 0.20 * 1.0 + 0.15 * (1 - 0.3) + 0.10 * 1.0
    assert g.score == pytest.approx(expect, abs=1e-4)


def test_false_breaks_are_stored_once(cfg: Config) -> None:
    b, now = scenario(cfg, "failed")
    con = db.connect(":memory:")
    store = FalseBreakStore(con, r_(cfg))
    assert store.update("X", b, now) >= 1
    store.update("X", b, now)
    store.seen.clear()
    store.update("X", b, now)
    rows = con.execute("SELECT COUNT(*), COUNT(DISTINCT ts) FROM false_breaks").fetchone()
    assert rows[0] == rows[1] >= 1


def test_chart_card_draws_every_layer(cfg: Config) -> None:
    b, now = scenario(cfg, "held")
    text = svg(Card("X grade A", "line", b["15m"][-40:], resistance=101.0, vwap=100.0, magnet=(99.0, 99.2),
                    marked=b["15m"][-2].ts, fills=[Fill(b["15m"][-1].ts, "B", 101.5)]))
    assert text.startswith("<svg") and text.endswith("</svg>")
    for part in ("resistance", "VWAP", "magnet", 'stroke-dasharray="6 4"', ">B</text>"):
        assert part in text


def test_coin_with_no_candles_yet_is_a_quiet_no(cfg: Config) -> None:
    """A coin that just joined the shortlist has no stored candles: no crash, no breakout, nothing stored."""
    empty: dict[str, list[Bar]] = {"5m": [], "15m": [], "1h": [], "1m_night": []}
    now = T0
    assert vote(cfg, empty, now).reasons == ("no live breakout",)
    assert FalseBreakStore(db.connect(":memory:"), r_(cfg)).update("X", empty, now) == 0
