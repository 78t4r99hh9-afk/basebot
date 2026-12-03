"""The Agent contract (page 2). All 10 agents follow it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from core.clock import perf_ms

Side = Literal["buy", "sell", "none"]


@dataclass(frozen=True)
class Ctx:
    """What an agent may read. Agents never call each other and never write."""

    coin: str
    now: datetime
    data: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Vote:
    """Vote = {agent, coin, side, score 0..1, veto, reasons, ms}."""

    agent: str
    coin: str
    side: Side
    score: float
    veto: bool
    reasons: tuple[str, ...]
    ms: float
    levels: Mapping[str, Any] = field(default_factory=dict)   # lines for the dashboard, fixed at vote time

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"{self.agent}: score {self.score} outside 0..1")
        if not all(isinstance(r, str) for r in self.reasons):
            raise ValueError(f"{self.agent}: reasons must be strings")


def no_vote(agent: str, coin: str, reason: str, ms: float = 0.0) -> Vote:
    """A "no": score 0, no veto. Missing, late or broken votes all become this."""
    return Vote(agent=agent, coin=coin, side="none", score=0.0, veto=False, reasons=(reason,), ms=ms)


class Agent(ABC):
    """class Agent: name: str; def run(ctx) -> Vote."""

    name: str

    @abstractmethod
    def run(self, ctx: Ctx) -> Vote:
        """Read ctx, return exactly one Vote, write nothing."""


def safe_run(agent: Agent, ctx: Ctx) -> Vote:
    """Run one agent. An exception becomes a "no" vote with the error in reasons."""
    start = perf_ms()
    try:
        vote = agent.run(ctx)
    except Exception as exc:  # noqa: BLE001 - contract: any error = "no"
        ms = perf_ms() - start
        return no_vote(agent.name, ctx.coin, f"error: {type(exc).__name__}: {exc}", ms)
    if not isinstance(vote, Vote) or vote.agent != agent.name or vote.coin != ctx.coin:
        ms = perf_ms() - start
        return no_vote(agent.name, ctx.coin, "error: agent broke the Vote contract", ms)
    return vote
