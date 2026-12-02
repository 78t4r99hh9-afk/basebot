"""Page 3: one clock. No agent calls time.time() on its own; a test checks that with grep."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from core.clock import ReplayClock, require_utc

ROOT = Path(__file__).resolve().parent.parent
WALL_CLOCK = re.compile(r"time\.time\(|datetime\.now\(|datetime\.utcnow\(|date\.today\(|time\.monotonic\(")


def test_only_clock_py_reads_the_wall_clock() -> None:
    offenders = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and "tests" not in p.parts and p != ROOT / "core" / "clock.py"
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if WALL_CLOCK.search(line)
    ]
    assert offenders == []


def test_naive_timestamp_is_refused() -> None:
    with pytest.raises(ValueError, match="without timezone"):
        require_utc(datetime(2026, 12, 1, 7, 0))  # noqa: DTZ001


def test_replay_clock_moves_forward_only() -> None:
    t0 = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)
    clock = ReplayClock(t0)
    clock.set(t0 + timedelta(minutes=1))
    with pytest.raises(ValueError, match="cannot go back"):
        clock.set(t0)


def test_replay_sleep_advances_time() -> None:
    t0 = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)
    clock = ReplayClock(t0)
    asyncio.run(clock.sleep(90))
    assert clock.now() == t0 + timedelta(seconds=90)
