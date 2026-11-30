"""Typed, fail-closed loader for config/risk.yaml.

Any missing key, unknown key, wrong type or out-of-range value raises
`ConfigError`. There are no defaults in code: every limit comes from the file.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Pct = Annotated[float, Field(gt=0, le=100)]
Bps = Annotated[float, Field(gt=0, le=10_000)]


class ConfigError(Exception):
    """Raised when the risk config is missing, malformed or unsafe."""


class RiskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["paper"]
    starting_equity_paper: Annotated[float, Field(gt=0)]
    max_drawdown_pct: Pct
    max_daily_loss_pct: Pct
    max_position_pct: Pct
    max_total_exposure_pct: Pct
    max_open_positions: Annotated[int, Field(ge=1)]
    min_confidence: Annotated[float, Field(ge=0, le=1)]
    max_slippage_bps: Bps
    max_position_vs_pool_pct: Pct
    exit_max_slippage_bps: Bps
    max_quote_age_seconds: Annotated[float, Field(gt=0)]

    @model_validator(mode="after")
    def _consistent(self) -> RiskConfig:
        if self.max_position_pct > self.max_total_exposure_pct:
            raise ValueError("max_position_pct must not exceed max_total_exposure_pct")
        if self.max_daily_loss_pct > self.max_drawdown_pct:
            raise ValueError("max_daily_loss_pct must not exceed max_drawdown_pct")
        return self


def parse_risk_config(text: str) -> RiskConfig:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError("risk config must be a YAML mapping")
    try:
        return RiskConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(str(e)) from e


def load_risk_config(path: Path | str) -> RiskConfig:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e}") from e
    return parse_risk_config(text)


def main(argv: list[str] | None = None) -> int:
    """`python -m basebot.config [path]`: validate a risk config and print it."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "config/risk.yaml"
    try:
        cfg = load_risk_config(path)
    except ConfigError as e:
        print(f"INVALID {path}\n{e}", file=sys.stderr)
        return 1
    print(f"OK {path}")
    for k, v in cfg.model_dump().items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
