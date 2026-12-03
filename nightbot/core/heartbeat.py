"""Heartbeat (page 4): the desk writes "alive" every N seconds; the watchdog and the dashboard read it."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from core.db import iso


def write(path: Path, now: datetime, loop_ms: float, open_coins: list[str], night: str | None) -> None:
    """Atomic write so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ts": iso(now), "loop_ms": round(loop_ms, 1), "open": open_coins,
                               "night": night, "pid": os.getpid()}))
    tmp.replace(path)


def read(path: Path) -> dict[str, Any] | None:
    try:
        data: dict[str, Any] = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    data["ts"] = datetime.fromisoformat(data["ts"])
    return data


def age_s(path: Path, now: datetime) -> float | None:
    """Seconds since the last heartbeat, None if there is none."""
    hb = read(path)
    return None if hb is None else (now - hb["ts"]).total_seconds()
