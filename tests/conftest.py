from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from basebot.config import RiskConfig, load_risk_config
from basebot.risk import RiskEngine

REPO = Path(__file__).resolve().parents[1]
RISK_YAML = REPO / "config" / "risk.yaml"

TOKEN_A = "0x" + "a" * 40
TOKEN_B = "0x" + "b" * 40
TOKEN_C = "0x" + "c" * 40
TOKEN_D = "0x" + "d" * 40
NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def cfg() -> RiskConfig:
    return load_risk_config(RISK_YAML)


@pytest.fixture
def engine(cfg: RiskConfig) -> RiskEngine:
    return RiskEngine(cfg)
