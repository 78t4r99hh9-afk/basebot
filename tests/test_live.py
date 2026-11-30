"""Opt-in live check against real APIs: `pytest -m live`. Skipped by default."""

from __future__ import annotations

import time

import pytest

from basebot.clock import SystemClock
from basebot.config import load_data_config, load_risk_config
from basebot.data.http import HttpxTransport
from basebot.data.wiring import build_stack
from basebot.scan import run_scan
from tests.conftest import REPO, RISK_YAML


@pytest.mark.live
def test_live_scan_meets_latency_budget() -> None:
    data = load_data_config(REPO / "config/data.yaml")
    risk = load_risk_config(RISK_YAML)
    t = HttpxTransport(data.http)
    clock = SystemClock()
    stack = build_stack(data, risk, t, clock, sleep=time.sleep)
    try:
        report = run_scan(stack, data, risk, clock)
    finally:
        stack.snapshots.close()
        t.close()
    assert report.rows
    assert report.warm.within_budget, report.warm.total_ms
    assert not report.warm.errors
