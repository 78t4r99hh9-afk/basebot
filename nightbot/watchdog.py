"""Watchdog (page 4): its own process. Restarts main.py once; still dead: pushes "DESK DOWN".

It never opens or closes a trade. Open positions stay protected by their stops on the exchange.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import structlog

from core import config, heartbeat, logs
from core.clock import LiveClock

ROOT = Path(__file__).resolve().parent
HB = ROOT / "data" / "heartbeat.json"
LOG = ROOT / "data" / "logs" / "night.log"
Action = Literal["ok", "restart", "desk_down", "wait"]
log = structlog.get_logger(agent="watchdog")


@dataclass
class WatchState:
    restarted_at: datetime | None = None
    down_pushed: bool = False


def decide(now: datetime, hb_ts: datetime | None, st: WatchState, dead_after: timedelta) -> Action:
    """Pure decision. Fresh heartbeat resets everything; one restart per outage; one DESK DOWN per outage."""
    alive = hb_ts is not None and now - hb_ts <= dead_after
    if alive and (st.restarted_at is None or hb_ts is not None and hb_ts > st.restarted_at):
        st.restarted_at, st.down_pushed = None, False
        return "ok"
    if st.restarted_at is None:
        st.restarted_at = now
        return "restart"
    if now - st.restarted_at > dead_after and not st.down_pushed:
        st.down_pushed = True
        return "desk_down"
    return "wait"


def desk_down_text(lines: list[str]) -> str:
    return "DESK DOWN\n" + "\n".join(lines)


def main() -> int:
    cfg = config.load()
    logs.setup(ROOT / "data" / "logs" / "watchdog.log")
    dead_after = timedelta(minutes=cfg.get("heartbeat.watchdog_restart_after_min"))
    every, n = cfg.get("heartbeat.watchdog_check_every_s"), cfg.get("heartbeat.desk_down_log_lines")
    clock, st = LiveClock(), WatchState()
    log.info("watchdog start", config_hash=cfg.hash)
    while True:
        hb = heartbeat.read(HB)
        action = decide(clock.now(), hb["ts"] if hb else None, st, dead_after)
        if action == "restart":
            log.warning("heartbeat stale: restarting main.py once")
            subprocess.Popen([sys.executable, str(ROOT / "main.py"), "night"], cwd=ROOT)  # noqa: S603
        elif action == "desk_down":
            from report.push import send  # noqa: PLC0415 - Telegram arrives in step 17

            send("problem", desk_down_text(logs.tail(LOG, n)))
        time.sleep(every)


if __name__ == "__main__":
    sys.exit(main())
