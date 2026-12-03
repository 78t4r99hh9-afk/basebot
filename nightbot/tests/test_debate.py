"""Page 11 Bull vs Bear: one side with no data votes no, numberless reasons score -2, LLM made-up facts drop."""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

import pytest

from agents.base import Ctx, Vote
from agents.debate import Debate, DebateRules, Reason, bear_rule_suggestions, grounded, judge
from conftest import T0
from core.config import Config

CHECKS = {"break": False, "volume": True, "above_vwap_ema50": True, "rsi": True, "wick": True, "magnet_clear": True}


def rules(cfg: Config, **kw: Any) -> DebateRules:
    from dataclasses import replace  # noqa: PLC0415
    return replace(DebateRules.from_config(cfg), **kw)


def chart(score: float = 0.8, rsi: float = 66, **lv: Any) -> Vote:
    levels = {"grade": "A", "strength_atr": 0.6, "vol_ratio": 2.3, "rsi": rsi, "wick_pct": 10, "resistance": 1.25,
              "room_atr": None, "trend_1h": True, "ema21_1h": 1.3, "ema50_1h": 1.2, "checks": dict(CHECKS), **lv}
    return Vote("04 Chart", "XYZ", "buy", score, False, ("grade A",), 0.0, levels=levels)


def whales(buy: float, sell: float, top: float | None = None, score: float = 0.8) -> Vote:
    return Vote("03 Whale", "XYZ", "buy", score, False, ("w",), 0.0,
                levels={"buy_n": 3, "buy_usd": buy, "sell_usd": sell, "top_buy_usd": top or buy / 3})


def ctx(votes: tuple[Vote, ...], **data: Any) -> Ctx:
    return Ctx("XYZ", T0, {"votes": votes, "regime": "CHOP", **data})


def test_page_example_6_vs_3(cfg: Config) -> None:
    """BULL: vol x2.3; whales $214k vs $38k; grade A  BEAR: fake break 31h ago; RSI 66 -> 6 vs 3 = 0.67."""
    v = Debate(rules(cfg)).run(ctx((chart(), whales(214_000, 38_000)), false_breaks=[T0 - timedelta(hours=31)]))
    lv = v.levels
    assert sorted(lv["bull"]) == sorted(["vol x2.3", "whales $214k vs $38k", "grade A (0.80)"])
    assert "fake break 31h ago" in lv["bear"] and "RSI 66" in lv["bear"] and "regime CHOP, size x0.6" in lv["bear"]
    assert lv["bull_pts"] == 6
    assert lv["strongest_bear"] == "fake break 31h ago" and lv["strongest_bear_key"] == "fake_break"


def test_one_side_with_no_data_votes_no(cfg: Config) -> None:
    only_bull = (chart(rsi=40), whales(214_000, 38_000))                    # nothing for the bear to quote
    v = Debate(rules(cfg)).run(Ctx("XYZ", T0, {"votes": only_bull, "regime": "TREND"}))
    assert v.score == 0.0 and v.side == "none" and v.reasons[0].startswith("no debate: bull 3 valid, bear 0 valid")
    assert Debate(rules(cfg)).run(Ctx("XYZ", T0, {})).score == 0.0          # no votes at all


def test_reason_without_a_number_scores_minus_2(cfg: Config) -> None:
    assert Reason("bull", "x", "looks strong", None, False).points == -2
    assert Reason("bull", "x", "vol x2.3", 2.3, False).points == 1
    assert Reason("bull", "x", "vol x2.3", 2.3, True).points == 2
    r = rules(cfg)
    bull = [Reason("bull", "a", "vol x2.3", 2.3, True), Reason("bull", "b", "p 0.7", 0.7, True),
            Reason("bull", "c", "looks strong", None, False)]
    bear = [Reason("bear", "d", "RSI 66", 66, False), Reason("bear", "e", "fake 31h", 31, True)]
    v = judge("XYZ", bull, bear, {}, r)
    assert v.levels["bull_pts"] == 2 and v.levels["bear_pts"] == 3 and v.score == pytest.approx(2 / 5, abs=1e-4)


def test_llm_made_up_fact_is_dropped(cfg: Config) -> None:
    words = {"vol x2.3": "volume is 2.3 times normal",
             "whales $214k vs $38k": "big buyers spent $214k against $38k of selling",
             "grade A (0.80)": "grade A and 9 insiders are buying"}       # 9 insiders: not in the data

    def fake_llm(side: str, texts: Any) -> list[str]:
        return [words.get(t, t) for t in texts]

    v = Debate(rules(cfg, llm_enabled=True), llm=fake_llm).run(
        ctx((chart(), whales(214_000, 38_000)), false_breaks=[T0 - timedelta(hours=31)]))
    assert "grade A and 9 insiders are buying" not in v.levels["bull"]
    assert "volume is 2.3 times normal" in v.levels["bull"] and len(v.levels["bull"]) == 2
    assert grounded("RSI 66", (66.0, 78.0)) and not grounded("RSI 67", (66.0,)) and not grounded("strong", (1.0,))


def test_llm_timeout_keeps_rule_text(cfg: Config) -> None:
    def slow(side: str, texts: Any) -> list[str]:
        time.sleep(0.3)
        return ["made up 99"] * len(texts)

    v = Debate(rules(cfg, llm_enabled=True, llm_timeout=0.05), llm=slow).run(ctx((chart(), whales(214_000, 38_000))))
    assert "vol x2.3" in v.levels["bull"]


def test_llm_is_off_unless_the_owner_says_so(cfg: Config) -> None:
    assert cfg.get("debate.llm_enabled") is False
    v = Debate(rules(cfg), llm=lambda side, texts: ["x 1"] * len(texts)).run(ctx((chart(), whales(214_000, 38_000))))
    assert "vol x2.3" in v.levels["bull"]


def test_standard_bear_checks_are_always_asked(cfg: Config) -> None:
    v = Debate(rules(cfg)).run(ctx((chart(), whales(300_000, 0, top=250_000))))
    checks = v.levels["checks"]
    assert set(checks) == {"btc_near_resistance", "fake_break_48h", "one_whale_only", "funding_crowded", "unlock_soon"}
    assert checks["btc_near_resistance"] == "no data" and checks["funding_crowded"].startswith("no data")
    assert "1 whale = 83% of buys ($250k)" in v.levels["bear"]
    old = Debate(rules(cfg)).run(ctx((chart(),), false_breaks=[T0 - timedelta(hours=49)]))
    assert old.levels["checks"]["fake_break_48h"] == "no"


def test_not_on_shortlist_and_late_vote_no(cfg: Config) -> None:
    v = Debate(rules(cfg)).run(ctx((chart(),), shortlist=("ABC",)))
    assert v.score == 0.0 and "shortlist" in v.reasons[0]
    ticks = iter([0.0, 5.0])
    late = Debate(rules(cfg), clock=lambda: next(ticks)).run(ctx((chart(), whales(214_000, 38_000))))
    assert late.score == 0.0 and late.reasons[0].startswith("late")


def test_same_bear_reason_winning_5_times_is_suggested(cfg: Config) -> None:
    r = rules(cfg)
    assert bear_rule_suggestions(["fake_break"] * 4 + ["rsi"], r) == []
    out = bear_rule_suggestions(["fake_break"] * 5 + ["rsi", None], r)
    assert out == ["suggest hard rule: 'fake_break' was the strongest bear reason in 5 losing trades"]


def test_loop_runs_the_debate_after_the_others_with_their_votes(cfg: Config, tmp_path: Any) -> None:
    import asyncio  # noqa: PLC0415

    from agents.base import Agent  # noqa: PLC0415
    from core import db  # noqa: PLC0415
    from core.bus import Bus  # noqa: PLC0415
    from core.clock import ReplayClock  # noqa: PLC0415
    from core.loop import LoopSettings, NightLoop, idle_components  # noqa: PLC0415
    from core.night import Calendar  # noqa: PLC0415

    class Fixed(Agent):
        def __init__(self, vote: Vote) -> None:
            self.name, self.vote = vote.agent, vote

        def run(self, ctx: Ctx) -> Vote:
            return self.vote

    comps = idle_components(1000.0, lambda coin, now: False)
    comps.agents = (Fixed(chart()), Fixed(whales(214_000, 38_000)))
    comps.judges = ((Debate(rules(cfg)), cfg.get("debate.max_s")),)
    comps.ctx_data = lambda coin, now: {"false_breaks": [now - timedelta(hours=31)]}
    loop = NightLoop(ReplayClock(T0), Calendar.from_config(cfg), LoopSettings.from_config(cfg), comps,
                     db.connect(":memory:"), Bus(), cfg, tmp_path / "hb.json")
    loop.start_night(T0)
    assert loop.st is not None
    loop.st.shortlist = ["XYZ"]
    votes = asyncio.run(loop.run_agents("XYZ", T0))
    assert [v.agent for v in votes] == ["04 Chart", "03 Whale", "08 Debate"]
    assert votes[-1].levels["bull_pts"] == 6 and "fake break 31h ago" in votes[-1].levels["bear"]
