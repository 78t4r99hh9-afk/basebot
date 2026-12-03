"""structlog setup: every line names its agent, goes to the console and to data/logs/night.log."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import structlog

SECRET_KEYS = frozenset({"api_key", "api_secret", "telegram_token", "secret", "token", "password", "key"})


def drop_secrets(_: Any, __: str, event: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Never print keys in logs (p1, p20): any field that looks like a secret is masked."""
    for k in list(event):
        if k.lower() in SECRET_KEYS:
            event[k] = "***"
    return event


def clock_stamper(clock: Any) -> Any:
    """Stamp every line with the desk clock, so replays log replay time (page 3: every time from the clock)."""
    def stamp(_: Any, __: str, event: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        event["timestamp"] = f"{clock.now():%Y-%m-%dT%H:%M:%SZ}"
        return event
    return stamp


def setup(log_file: Path | None, clock: Any = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(format="%(message)s", level=logging.INFO, handlers=handlers, force=True)
    structlog.configure(
        processors=[structlog.stdlib.add_log_level, drop_secrets,
                    clock_stamper(clock) if clock is not None
                    else structlog.processors.TimeStamper(fmt="%Y-%m-%dT%H:%M:%SZ", utc=True),
                    structlog.dev.ConsoleRenderer(colors=False)],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def tail(log_file: Path, n: int) -> list[str]:
    """Last n lines of the log, for "DESK DOWN"."""
    if not log_file.exists():
        return []
    with log_file.open(errors="replace") as f:
        return [line.rstrip("\n") for line in deque(f, maxlen=n)]
