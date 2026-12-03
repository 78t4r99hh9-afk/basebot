"""Pushes to the owner's Telegram (page 17). Until step 17 a push is a log line tagged push=True."""

from __future__ import annotations

import structlog

log = structlog.get_logger(agent="push")


def send(kind: str, text: str) -> None:
    """Send one push. Step 17 adds Telegram, quiet hours and the nightly cap."""
    log.warning("push", push=True, kind=kind, text=text)
