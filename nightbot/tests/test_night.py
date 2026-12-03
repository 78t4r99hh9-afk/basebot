"""Page 4 calendar: window in local time (California), cutoff, weekend, session table in UTC."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from core.config import Config
from core.night import Calendar

LA = ZoneInfo("America/Los_Angeles")


def la(y: int, mo: int, d: int, h: int, mi: int = 0) -> datetime:
    return datetime(y, mo, d, h, mi, tzinfo=LA).astimezone(UTC)


@pytest.fixture
def cal(cfg: Config) -> Calendar:
    return Calendar.from_config(cfg)


@pytest.mark.parametrize(("h", "mi", "inside"), [(22, 59, False), (23, 0, True), (3, 0, True), (6, 59, True),
                                                 (7, 0, False), (12, 0, False)])
def test_window_is_local_23_to_07(cal: Calendar, h: int, mi: int, inside: bool) -> None:
    assert cal.in_window(la(2026, 12, 1, h, mi)) is inside


def test_night_id_is_the_start_date(cal: Calendar) -> None:
    assert cal.night_id(la(2026, 11, 30, 23, 30)) == "2026-11-30"
    assert cal.night_id(la(2026, 12, 1, 2, 31)) == "2026-11-30"
    assert cal.night_id(la(2026, 12, 1, 12, 0)) is None


def test_entries_stop_at_0615(cal: Calendar) -> None:
    assert cal.entries_open(la(2026, 12, 1, 6, 14))
    assert not cal.entries_open(la(2026, 12, 1, 6, 15))
    assert not cal.entries_open(la(2026, 12, 1, 22, 0))


def test_weekend_nights_start_friday_and_saturday(cal: Calendar) -> None:
    assert cal.weekend(la(2026, 12, 4, 23, 30))          # Fri night
    assert cal.weekend(la(2026, 12, 6, 3, 0))            # Sat night, after midnight
    assert not cal.weekend(la(2026, 12, 6, 23, 30))      # Sun night
    assert cal.size_mult(la(2026, 12, 4, 23, 30)) == 0.7


@pytest.mark.parametrize(("utc_h", "utc_m", "name", "size"), [
    (22, 0, "late_us", 1.0), (0, 30, "dead_zone", 1.0), (2, 0, "asia_open", 1.0), (5, 0, "pre_europe", 0.8),
    (10, 0, "outside_table", 1.0)])
def test_session_table_is_utc(cal: Calendar, utc_h: int, utc_m: int, name: str, size: float) -> None:
    s = cal.session(datetime(2026, 12, 2, utc_h, utc_m, tzinfo=UTC))
    assert (s.name, s.size_mult) == (name, size)


def test_dead_zone_volume_rule(cal: Calendar) -> None:
    assert cal.session(datetime(2026, 12, 2, 1, 0, tzinfo=UTC)).min_volume_mult == 1.5


def test_california_night_falls_outside_the_utc_table(cal: Calendar) -> None:
    """Owner chose to keep UTC. 23:00-07:00 PST = 07:00-15:00 UTC: no session row applies."""
    for t in [la(2026, 11, 30, 23)] + [la(2026, 12, 1, h) for h in range(7)]:
        assert cal.session(t).name == "outside_table"


def test_dst_keeps_local_window(cal: Calendar) -> None:
    assert cal.in_window(la(2026, 3, 7, 23, 0))          # night spanning the March DST change
    assert cal.in_window(la(2026, 3, 8, 6, 59))
    assert not cal.in_window(la(2026, 3, 8, 7, 0))


def test_next_start(cal: Calendar) -> None:
    assert cal.next_start(la(2026, 12, 1, 12, 0)) == la(2026, 12, 1, 23, 0)
    assert cal.next_start(la(2026, 12, 1, 23, 30)) == la(2026, 12, 1, 23, 30)


def test_last_start(cal: Calendar) -> None:
    assert cal.last_start(la(2026, 12, 1, 2, 0)) == la(2026, 11, 30, 23, 0)
    assert cal.last_start(la(2026, 12, 1, 12, 0)) == la(2026, 11, 30, 23, 0)
    assert cal.last_start(la(2026, 12, 1, 23, 30)) == la(2026, 12, 1, 23, 0)
