from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from basebot.config import ConfigError, load_risk_config, main, parse_risk_config
from tests.conftest import RISK_YAML


def _base() -> dict[str, object]:
    raw = yaml.safe_load(RISK_YAML.read_text())
    assert isinstance(raw, dict)
    return raw


def _dump(d: dict[str, object]) -> str:
    return yaml.safe_dump(d)


def test_repo_config_loads() -> None:
    cfg = load_risk_config(RISK_YAML)
    assert cfg.mode == "paper"
    assert cfg.starting_equity_paper == 10000
    assert cfg.max_drawdown_pct == 10
    assert cfg.max_position_pct == 1
    assert cfg.max_total_exposure_pct == 5
    assert cfg.max_daily_loss_pct == 1
    assert cfg.max_open_positions == 3
    assert cfg.min_confidence == 0.60
    assert cfg.max_slippage_bps == 150


@pytest.mark.parametrize("key", list(_base().keys()))
def test_missing_key_rejected(key: str) -> None:
    d = _base()
    del d[key]
    with pytest.raises(ConfigError):
        parse_risk_config(_dump(d))


def test_unknown_key_rejected() -> None:
    d = _base() | {"max_leverage": 3}
    with pytest.raises(ConfigError):
        parse_risk_config(_dump(d))


@pytest.mark.parametrize("mode", ["live", "LIVE", "Paper", ""])
def test_only_paper_mode(mode: str) -> None:
    with pytest.raises(ConfigError):
        parse_risk_config(_dump(_base() | {"mode": mode}))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_drawdown_pct", 0),
        ("max_drawdown_pct", 150),
        ("max_position_pct", -1),
        ("max_open_positions", 0),
        ("max_open_positions", 2.5),
        ("min_confidence", 1.2),
        ("max_slippage_bps", 0),
        ("max_slippage_bps", 20_000),
        ("starting_equity_paper", 0),
        ("max_quote_age_seconds", 0),
        ("max_position_pct", "1"),  # strings are not coerced
        ("max_drawdown_pct", "10%"),
        ("max_drawdown_pct", True),
    ],
)
def test_out_of_range_or_wrong_type_rejected(key: str, value: object) -> None:
    with pytest.raises(ConfigError):
        parse_risk_config(_dump(_base() | {key: value}))


def test_position_cannot_exceed_exposure() -> None:
    d = _base() | {"max_position_pct": 6, "max_total_exposure_pct": 5}
    with pytest.raises(ConfigError, match="max_position_pct"):
        parse_risk_config(_dump(d))


def test_daily_loss_cannot_exceed_drawdown() -> None:
    d = _base() | {"max_daily_loss_pct": 12, "max_drawdown_pct": 10}
    with pytest.raises(ConfigError, match="max_daily_loss_pct"):
        parse_risk_config(_dump(d))


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "foo: [unclosed"])
def test_malformed_yaml_rejected(text: str) -> None:
    with pytest.raises(ConfigError):
        parse_risk_config(text)


def test_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_risk_config(tmp_path / "nope.yaml")


def test_config_is_frozen() -> None:
    cfg = load_risk_config(RISK_YAML)
    with pytest.raises(Exception):  # noqa: B017 - pydantic raises ValidationError
        cfg.max_position_pct = 50  # type: ignore[misc]


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(RISK_YAML)]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("mode: live\n")
    assert main([str(bad)]) == 1
    assert "INVALID" in capsys.readouterr().err
