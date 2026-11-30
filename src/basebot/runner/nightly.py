"""Nightly research job: fetch history -> fit calibration -> brain review.

Runs in a background thread so trading continues. Each step is isolated: a
failure is recorded and alerted, and later steps that depend on it are skipped.
The last run date is persisted so a restart does not re-run (or skip) a night.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

from basebot.clock import Clock
from basebot.config import DataConfig, ExecutionConfig, RiskConfig, RunnerConfig, StrategyConfig
from basebot.constants import ERROR_SNIPPET_CHARS, MS_PER_SECOND
from basebot.data.wiring import DataStack
from basebot.runner.ops import Alerts, Level

log = logging.getLogger("basebot")

API_KEY_ENV = "ANTHROPIC_API_KEY"
Step = Callable[[], str]


class Nightly:
    def __init__(
        self,
        cfg: RunnerConfig,
        clock: Clock,
        alerts: Alerts,
        steps: list[tuple[str, Step]],
        state_file: Path,
    ) -> None:
        self.cfg, self.clock, self.alerts, self.steps = cfg, clock, alerts, steps
        self.state_file = state_file
        self.status: dict[str, Any] = {}
        self._thread: threading.Thread | None = None

    def last_run(self) -> date | None:
        if not self.state_file.exists():
            return None
        return date.fromisoformat(json.loads(self.state_file.read_text())["last_run_date"])

    def due(self, now: datetime) -> bool:
        return now.hour >= self.cfg.nightly_utc_hour and self.last_run() != now.date()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def maybe_start(self) -> bool:
        now = self.clock.now()
        if self.running() or not self.due(now):
            return False
        self._mark(now)  # claim the night before starting: no double runs
        self._thread = threading.Thread(target=self.run_once, name="nightly", daemon=True)
        self._thread.start()
        return True

    def _mark(self, now: datetime) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({"last_run_date": now.date().isoformat()}))

    def run_once(self) -> dict[str, Any]:
        started = self.clock.now()
        results: dict[str, Any] = {}
        for name, step in self.steps:
            t0 = time.monotonic()
            try:
                msg = step()
                results[name] = {"ok": True, "detail": msg}
            except Exception as e:  # each step isolated; record and stop the chain
                log.exception("nightly step %s failed", name)
                results[name] = {"ok": False, "detail": str(e)[:ERROR_SNIPPET_CHARS]}
                self.alerts.raise_(f"nightly:{name}", Level.WARNING, f"nightly {name} failed: {e}")
                break
            finally:
                results.setdefault(name, {})["seconds"] = round(time.monotonic() - t0)
        self.status = {
            "started": started.isoformat(),
            "finished": self.clock.now().isoformat(),
            "steps": results,
        }
        log.info("nightly done: %s", {k: v.get("ok") for k, v in results.items()})
        return self.status


def default_steps(
    risk: RiskConfig,
    data: DataConfig,
    ex: ExecutionConfig,
    strat: StrategyConfig,
    make_stack: Callable[[], DataStack],
    clock: Clock,
) -> list[tuple[str, Step]]:
    """The production chain. Imports are local so the order path never loads them."""

    def fetch() -> str:
        from basebot.research.history import fetch_histories, save

        stack = make_stack()
        hs = fetch_histories(stack, risk, data, ex, strat, clock, log=log.info)
        for h in hs:
            save(h, Path(strat.research.history_dir))
        stack.snapshots.close()
        return f"{len(hs)} pool histories"

    def fit_step() -> str:
        from basebot.research.dataset import build_samples, prepare
        from basebot.research.fit import fit
        from basebot.research.history import load_all

        hs = load_all(Path(strat.research.history_dir))
        samples = build_samples([prepare(h, strat, ex) for h in hs], strat)
        art = fit(samples, len(hs), strat, risk)
        art.save(Path(strat.research.artifact_path))
        problems = art.validity(clock.now(), strat)
        return f"{len(samples)} samples; calibration {problems or 'valid'}"

    def review() -> str:
        from basebot.brain import __main__ as brain_cli

        if not os.environ.get(API_KEY_ENV):
            rc = brain_cli.main(["review", "--dry-run"])
            return f"no {API_KEY_ENV}: wrote context only (rc={rc})"
        rc = brain_cli.main(["review"])
        if rc != 0:
            raise RuntimeError(f"brain review exited {rc}")
        return "review written"

    return [("fetch", fetch), ("fit", fit_step), ("review", review)]


__all__ = ["MS_PER_SECOND", "Nightly", "default_steps"]
