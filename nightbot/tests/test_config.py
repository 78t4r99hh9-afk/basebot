"""Page 2 config rule: every bracketed number lives in config.yaml, with its page, once."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core import config

ROOT = Path(__file__).resolve().parent.parent
NUMBER = re.compile(r":\s*[\[{]?-?\d")


def test_loads_and_hash_is_stable() -> None:
    a, b = config.load(), config.load()
    assert a.hash == b.hash and len(a.hash) == 12


def test_hash_changes_when_a_number_changes(tmp_path: Path) -> None:
    text = (ROOT / "config.yaml").read_text().replace("risk_pct: 0.8", "risk_pct: 0.7")
    other = tmp_path / "config.test.yaml"
    other.write_text(text)
    assert config.load(other).hash != config.load().hash


def test_every_number_names_its_page() -> None:
    missing = [
        f"{i}: {line}"
        for i, line in enumerate((ROOT / "config.yaml").read_text().splitlines(), 1)
        if NUMBER.search(line.split("#")[0]) and not re.search(r"#.*\bp\d{1,2}\b", line)
    ]
    assert missing == []


def test_missing_key_refuses() -> None:
    with pytest.raises(config.ConfigError):
        config.load().get("risk.no_such_rule")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("scanner.min_volume_24h_usd", 3_000_000),
        ("regime.chop_size_mult", 0.6),
        ("whales.buy_count", 3),
        ("chart.resistance_bars_15m", 20),
        ("flow.max_spread_pct", 0.25),
        ("forecast.min_p_win", 0.60),
        ("sentiment.spam_score_max", 0.6),
        ("debate.min_valid_reasons", 2),
        ("risk.risk_pct", 0.8),
        ("chief.min_wscore", 0.70),
    ],
)
def test_crew_rules_from_page_1(key: str, value: float) -> None:
    assert config.load().get(key) == value


def test_weights_sum_to_one() -> None:
    cfg = config.load()
    for section in ("scanner", "whales", "chart", "flow"):
        assert sum(cfg.get(f"{section}.weights").values()) == pytest.approx(1.0)


def test_no_rule_numbers_in_code() -> None:
    """Rule numbers belong in config.yaml. Scans code for float literals like 0.8 or 1.5."""
    floats = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.])")
    offenders = []
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts or "tests" in path.parts:
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#")[0]
            if floats.search(code) and "0.0" not in code and "1.0" not in code:
                offenders.append(f"{path.relative_to(ROOT)}:{i}: {line.strip()}")
    assert offenders == []
