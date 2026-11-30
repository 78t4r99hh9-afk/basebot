"""Operations plumbing: kill switches, health file, alerts with cooldown."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from basebot.config import AlertsConfig, RunnerConfig
from basebot.constants import ALERT_TIMEOUT_SECONDS

log = logging.getLogger("basebot")

KILL = "KILL"  # stop the loop: no orders of any kind
HALT_ENTRIES = "HALT_ENTRIES"  # no new entries; exits keep running


class Switches:
    def __init__(self, cfg: RunnerConfig) -> None:
        self.dir = Path(cfg.control_dir)

    def killed(self) -> bool:
        return (self.dir / KILL).exists()

    def entries_halted(self) -> bool:
        return (self.dir / HALT_ENTRIES).exists() or self.killed()

    def set(self, name: str, reason: str, now: datetime) -> Path:
        if name not in (KILL, HALT_ENTRIES):
            raise ValueError(name)
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / name
        p.write_text(f"{now.isoformat()} {reason}\n")
        return p

    def clear(self, name: str) -> bool:
        p = self.dir / name
        if p.exists():
            p.unlink()
            return True
        return False


class Level(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Alerts:
    """Every alert is logged; repeats of the same key are suppressed for the cooldown.
    If the webhook env var is set, alerts are also POSTed there (best effort)."""

    def __init__(
        self,
        cfg: AlertsConfig,
        clock_now: Callable[[], datetime],
        post: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.cfg, self.now = cfg, clock_now
        self.last: dict[str, datetime] = {}
        self.sent: list[dict[str, Any]] = []
        self.url = os.environ.get(cfg.webhook_env) or None
        self.post = post or _post_json
        self._lock = threading.Lock()

    def raise_(self, key: str, level: Level, message: str, **detail: Any) -> bool:
        now = self.now()
        with self._lock:
            prev = self.last.get(key)
            if prev is not None and now - prev < timedelta(minutes=self.cfg.cooldown_minutes):
                return False
            self.last[key] = now
        event = {
            "ts": now.isoformat(),
            "key": key,
            "level": str(level),
            "message": message,
            "detail": detail,
        }
        self.sent.append(event)
        log.log(
            logging.CRITICAL if level is Level.CRITICAL else logging.WARNING,
            "ALERT %s",
            json.dumps(event, default=str),
        )
        if self.url:
            try:
                self.post(self.url, event)
            except Exception as e:  # alert delivery must never break the loop
                log.error("alert webhook failed: %s", e)
        return True


def _post_json(url: str, body: dict[str, Any]) -> None:
    httpx.post(url, json=body, timeout=ALERT_TIMEOUT_SECONDS).raise_for_status()


def write_health(path: Path, health: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(health, indent=1, default=str, sort_keys=True))
    tmp.replace(path)  # atomic: readers never see a half-written file


def setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    root = logging.getLogger("basebot")
    root.setLevel(logging.INFO)
    if not root.handlers:
        fh = logging.FileHandler(path)
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(fh)
        root.addHandler(sh)
