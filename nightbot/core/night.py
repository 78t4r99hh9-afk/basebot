"""The night calendar (page 4): window, entry cutoff, sessions, weekend size. Pure functions of the clock."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from core.clock import require_utc, to_local
from core.config import Config


@dataclass(frozen=True)
class Session:
    """One row of the page 4 session table. "outside_table" = hours the table doesn't name: normal rules."""

    name: str
    min_volume_mult: float
    size_mult: float
    breakouts: bool


def hm(text: str) -> time:
    h, m = text.split(":")
    return time(int(h), int(m))


def in_span(t: time, start: time, end: time) -> bool:
    """[start, end) on a 24h clock; end 00:00 means midnight; spans may cross midnight."""
    if start < end:
        return start <= t < end
    return t >= start or t < end


@dataclass(frozen=True)
class Calendar:
    """Answers "is it night?", "may we enter?", "which session?" for any UTC instant."""

    tz: str
    start: time
    end: time
    entries_stop: time
    weekend_days: tuple[int, ...]
    weekend_mult: float
    sessions_tz: str
    sessions: tuple[tuple[time, time, Session], ...]

    @classmethod
    def from_config(cls, cfg: Config) -> Calendar:
        days = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
        rows = tuple(
            (hm(s["start"]), hm(s["end"]),
             Session(name, s["min_volume_mult"], s["size_mult"], s["breakouts"]))
            for name, s in cfg.get("night.sessions").items())
        return cls(tz=cfg.get("desk.timezone"), start=hm(cfg.get("night.start")), end=hm(cfg.get("night.end")),
                   entries_stop=hm(cfg.get("night.entries_stop")),
                   weekend_days=tuple(days.index(d.lower()) for d in cfg.get("night.weekend_start_days")),
                   weekend_mult=cfg.get("night.weekend_size_mult"), sessions_tz=cfg.get("night.sessions_tz"),
                   sessions=rows)

    def local(self, now: datetime) -> datetime:
        return to_local(now, self.tz)

    def in_window(self, now: datetime) -> bool:
        return in_span(self.local(now).time(), self.start, self.end)

    def night_id(self, now: datetime) -> str | None:
        """The local date the night started on, e.g. "2026-11-30" for 23:00 Nov 30 -> 07:00 Dec 1."""
        if not self.in_window(now):
            return None
        local = self.local(now)
        started: date = local.date() if local.time() >= self.start else local.date() - timedelta(days=1)
        return started.isoformat()

    def entries_open(self, now: datetime) -> bool:
        return self.in_window(now) and not in_span(self.local(now).time(), self.entries_stop, self.end)

    def weekend(self, now: datetime) -> bool:
        nid = self.night_id(now)
        return nid is not None and date.fromisoformat(nid).weekday() in self.weekend_days

    def session(self, now: datetime) -> Session:
        t = to_local(now, self.sessions_tz).time() if self.sessions_tz != "UTC" else require_utc(now).time()
        for start, end, s in self.sessions:
            if in_span(t, start, end):
                return s
        return Session("outside_table", 1.0, 1.0, True)

    def size_mult(self, now: datetime) -> float:
        """Calendar part of sizing: weekend x session. Streak and regime parts live elsewhere."""
        return (self.weekend_mult if self.weekend(now) else 1.0) * self.session(now).size_mult

    def last_start(self, now: datetime) -> datetime:
        """UTC instant the most recent night window began (VWAP is measured from here)."""
        local = self.local(now)
        candidate = datetime.combine(local.date(), self.start, tzinfo=local.tzinfo)
        if candidate > local:
            candidate = datetime.combine(local.date() - timedelta(days=1), self.start, tzinfo=local.tzinfo)
        return require_utc(candidate)

    def next_start(self, now: datetime) -> datetime:
        """UTC instant of the next night start (now if inside a window)."""
        local = self.local(now)
        if self.in_window(now):
            return require_utc(now)
        candidate = datetime.combine(local.date(), self.start, tzinfo=local.tzinfo)
        if candidate <= local:
            candidate += timedelta(days=1)
        return require_utc(candidate)
