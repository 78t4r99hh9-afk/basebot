"""Page 4 limits per night."""

from __future__ import annotations

from datetime import timedelta

from conftest import T0
from core.config import Config
from core.limits import NightLimits


def lim(cfg: Config) -> NightLimits:
    return NightLimits.from_config(cfg, equity_start=10_000)


def test_max_entries_per_night(cfg: Config) -> None:
    n = lim(cfg)
    for i in range(6):
        assert n.night_block(T0, 10_000) is None
        n.on_entry(f"C{i}")
    assert n.night_block(T0, 10_000) == "max 6 entries tonight"


def test_max_open_and_same_coin(cfg: Config) -> None:
    n = lim(cfg)
    assert n.coin_block("XYZ", ["A", "B", "C"]) == "max 3 open"
    n.on_entry("XYZ")
    n.on_entry("XYZ")
    assert n.coin_block("XYZ", []) == "max 2 entries on XYZ"
    assert n.coin_block("ABC", []) is None


def test_night_loss_limit_latches_until_morning(cfg: Config) -> None:
    n = lim(cfg)
    assert n.night_block(T0, 9_751) is None
    assert n.night_block(T0, 9_750) == "night loss limit 2.5% hit"
    assert n.night_block(T0, 10_500) == "night loss limit 2.5% hit"      # recovering doesn't reopen


def test_three_losses_pause_45_then_half_size(cfg: Config) -> None:
    n = lim(cfg)
    assert n.on_close(-10, T0) is None
    assert n.on_close(+5, T0) is None                                     # a win resets the count
    n.on_close(-10, T0)
    n.on_close(-10, T0)
    msg = n.on_close(-10, T0)
    assert msg is not None and "pause 45 min" in msg
    assert n.night_block(T0 + timedelta(minutes=44), 10_000) is not None
    assert n.night_block(T0 + timedelta(minutes=45), 10_000) is None
    assert n.size_mult == 0.5
