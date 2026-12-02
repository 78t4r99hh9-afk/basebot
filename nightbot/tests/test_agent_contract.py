"""Page 2 Agent contract: one Vote per run, exceptions become a "no" with the error."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from agents.base import Agent, Ctx, Vote, safe_run

CTX = Ctx(coin="XYZ", now=datetime(2026, 11, 30, 2, 31, tzinfo=UTC))


class Good(Agent):
    name = "good"

    def run(self, ctx: Ctx) -> Vote:
        return Vote("good", ctx.coin, "buy", 0.74, False, ("vol x3.1",), 1.0)


class Broken(Agent):
    name = "broken"

    def run(self, ctx: Ctx) -> Vote:
        raise RuntimeError("feed gone")


class Liar(Agent):
    name = "liar"

    def run(self, ctx: Ctx) -> Vote:
        return Vote("someone_else", ctx.coin, "buy", 1.0, False, (), 0.0)


def test_good_vote_passes_through() -> None:
    assert safe_run(Good(), CTX).score == 0.74


def test_exception_becomes_no_vote_with_error() -> None:
    vote = safe_run(Broken(), CTX)
    assert (vote.score, vote.veto, vote.side) == (0.0, False, "none")
    assert "RuntimeError: feed gone" in vote.reasons[0]


def test_wrong_agent_name_becomes_no_vote() -> None:
    assert safe_run(Liar(), CTX).score == 0.0


@given(st.floats(allow_nan=False).filter(lambda x: not 0 <= x <= 1))
def test_score_outside_range_is_refused(score: float) -> None:
    with pytest.raises(ValueError):
        Vote("a", "XYZ", "buy", score, False, (), 0.0)
