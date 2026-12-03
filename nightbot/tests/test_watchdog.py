"""Page 4 watchdog: restart once, then one DESK DOWN with the last log lines. Never trades."""

from __future__ import annotations

import ast
import asyncio
from datetime import timedelta
from pathlib import Path

from conftest import T0
from core import config, db, heartbeat, logs
from core.bus import Bus
from core.clock import ReplayClock
from core.loop import LoopSettings, NightLoop, idle_components
from core.night import Calendar
from watchdog import WatchState, decide, desk_down_text

DEAD = timedelta(minutes=5)
ROOT = Path(__file__).resolve().parent.parent


def test_restart_once_then_desk_down_once() -> None:
    st, hb = WatchState(), T0
    assert decide(T0 + timedelta(minutes=4), hb, st, DEAD) == "ok"
    assert decide(T0 + timedelta(minutes=6), hb, st, DEAD) == "restart"
    assert decide(T0 + timedelta(minutes=8), hb, st, DEAD) == "wait"
    assert decide(T0 + timedelta(minutes=12), hb, st, DEAD) == "desk_down"
    assert decide(T0 + timedelta(minutes=20), hb, st, DEAD) == "wait"


def test_fresh_heartbeat_after_restart_resets(cfg: object) -> None:
    st = WatchState()
    assert decide(T0 + timedelta(minutes=6), T0, st, DEAD) == "restart"
    assert decide(T0 + timedelta(minutes=7), T0 + timedelta(minutes=7), st, DEAD) == "ok"
    assert decide(T0 + timedelta(minutes=13), T0 + timedelta(minutes=7), st, DEAD) == "restart"


def test_desk_down_carries_last_20_lines(tmp_path: Path) -> None:
    f = tmp_path / "night.log"
    f.write_text("\n".join(f"line {i}" for i in range(50)))
    text = desk_down_text(logs.tail(f, 20))
    assert text.startswith("DESK DOWN") and "line 30" in text and "line 29" not in text


def test_heartbeat_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "hb.json"
    heartbeat.write(p, T0, 812.4, ["XYZ"], "2026-11-30")
    assert heartbeat.age_s(p, T0 + timedelta(seconds=181)) == 181
    assert heartbeat.read(p) is not None and heartbeat.read(p)["open"] == ["XYZ"]  # type: ignore[index]


def test_watchdog_never_touches_orders() -> None:
    tree = ast.parse((ROOT / "watchdog.py").read_text())
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and (m.startswith("exec") or m.startswith("manage") or m == "ccxt") for m in names)


def test_heartbeat_beats_outside_the_night_window(cfg: object, tmp_path: Path) -> None:
    """Daytime: no trading, but the watchdog must still see the desk alive."""
    c = config.load()
    noon = T0 + timedelta(hours=13)                       # 13:00 PST
    clock = ReplayClock(noon)
    loop = NightLoop(clock, Calendar.from_config(c), LoopSettings.from_config(c),
                     idle_components(0.0, lambda coin, now: True), db.connect(":memory:"), Bus(), c,
                     tmp_path / "hb.json")
    asyncio.run(loop.run(until=noon + timedelta(minutes=3)))
    assert heartbeat.age_s(tmp_path / "hb.json", clock.now()) is not None
    assert heartbeat.age_s(tmp_path / "hb.json", clock.now()) <= 60  # type: ignore[operator]
