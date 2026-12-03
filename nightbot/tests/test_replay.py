"""Replay never reads after the moment it replays."""

from __future__ import annotations

from datetime import timedelta

from agents.chart import Bar
from conftest import T0
from core.replay import cut


def test_cut_drops_every_candle_that_starts_at_or_after_t() -> None:
    bars = {"5m": [Bar(T0 + timedelta(minutes=5 * i), 1, 1, 1, 1, 1) for i in range(10)]}
    out = cut(bars, T0 + timedelta(minutes=20))
    assert [b.ts for b in out["5m"]] == [T0 + timedelta(minutes=5 * i) for i in range(4)]
    assert cut(bars, T0)["5m"] == []
