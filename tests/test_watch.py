"""Watch-only agent: no order path, secrets stay out of logs, report content."""

from __future__ import annotations

import ast
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from basebot.regimes.watch import Signal, Telegram, WatchConfig

SRC = Path(__file__).resolve().parents[1] / "src" / "basebot" / "regimes"


def test_watch_mode_is_on_in_owner_config() -> None:
    c = WatchConfig.load("config.yaml")
    assert c.tick_seconds == 30 and c.morning_hm == (8, 0) and c.rediscover_hm == (1, 0)


def test_regime_agent_has_no_order_path() -> None:
    """Nothing in the regime agent may import the paper broker, the trader or any signing."""
    for f in SRC.rglob("*.py"):
        tree = ast.parse(f.read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module:
                assert not n.module.startswith("basebot.execution"), f
                assert "eth_account" not in n.module and "web3" not in n.module, f


def test_telegram_token_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    class R:
        is_success = False
        status_code = 401

    def post(u: str, b: dict[str, Any]) -> R:
        sent.append((u, b))
        return R()

    tg = Telegram("123:SECRET-TOKEN", "42", post=post)
    with caplog.at_level(logging.DEBUG):
        assert tg.send("hello <b>$MEME</b>") is False
    assert sent and "SECRET-TOKEN" in sent[0][0]
    assert sent[0][1]["text"] == "hello <b>$MEME</b>"  # plain text, no parse_mode
    assert "parse_mode" not in sent[0][1]
    assert "SECRET-TOKEN" not in caplog.text


def test_telegram_failure_never_raises() -> None:
    def boom(u: str, b: dict[str, Any]) -> Any:
        raise OSError("network down")

    assert Telegram("t", "c", post=boom).send("x") is False
    assert Telegram(None, None).send("x") is False  # unconfigured: log only


def test_morning_report_sections() -> None:
    from basebot.regimes.brake import BrakeConfig
    from basebot.regimes.watch import Watcher

    w = Watcher.__new__(Watcher)
    w.pools, w.gaps = {}, ["XDP: both price sources agree again after a 12-minute gap"]
    w.brake_cfg = BrakeConfig.load("config.yaml")
    w.cfg = WatchConfig.load("config.yaml")
    at = datetime(2026, 11, 30, 18, tzinfo=UTC).isoformat()  # Nov 30 10:00 PT
    w.signals = [Signal(at, "KTA", "RANGING", "RANGING", "bounce", 1.0, 0.98, ["x"])]
    text = w.morning_report(date(2026, 12, 1))
    for must in (
        "WATCH-ONLY",
        "1. Regimes now",
        "2. Yesterday: 0 trades",
        "Would-be signals: 1",
        "3. Brake",
        "15% drawdown",
        "4. Night-shift",
        "12-minute gap",
        "no profit expected or implied",
    ):
        assert must in text, must
