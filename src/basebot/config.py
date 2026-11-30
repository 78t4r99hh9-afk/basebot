"""Typed, fail-closed loader for config/risk.yaml.

Any missing key, unknown key, wrong type or out-of-range value raises
`ConfigError`. There are no defaults in code: every limit comes from the file.
"""

from __future__ import annotations

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    field_validator,
    model_validator,
)

from basebot.types import Address

Pct = Annotated[float, Field(gt=0, le=100)]
Bps = Annotated[float, Field(gt=0, le=10_000)]


class ConfigError(Exception):
    """Raised when the risk config is missing, malformed or unsafe."""


_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)


class SafetyFlag(StrEnum):
    """Token-contract risk flags reported by GoPlus / Honeypot.is."""

    HONEYPOT = "honeypot"
    SIMULATION_FAILED = "simulation_failed"
    CANNOT_BUY = "cannot_buy"
    CANNOT_SELL_ALL = "cannot_sell_all"
    NOT_OPEN_SOURCE = "not_open_source"
    PROXY = "proxy"
    MINTABLE = "mintable"
    HIDDEN_OWNER = "hidden_owner"
    OWNER_CHANGE_BALANCE = "owner_change_balance"
    CAN_TAKE_BACK_OWNERSHIP = "can_take_back_ownership"
    SELFDESTRUCT = "selfdestruct"
    EXTERNAL_CALL = "external_call"
    TRANSFER_PAUSABLE = "transfer_pausable"
    BLACKLIST = "blacklist"
    SLIPPAGE_MODIFIABLE = "slippage_modifiable"
    PERSONAL_SLIPPAGE_MODIFIABLE = "personal_slippage_modifiable"
    TRADING_COOLDOWN = "trading_cooldown"
    ANTI_WHALE_MODIFIABLE = "anti_whale_modifiable"
    HONEYPOT_SAME_CREATOR = "honeypot_same_creator"


# These may never be removed from forbidden_flags: config refuses to load without them.
MANDATORY_FORBIDDEN_FLAGS = frozenset(
    {
        SafetyFlag.HONEYPOT,
        SafetyFlag.SIMULATION_FAILED,
        SafetyFlag.CANNOT_BUY,
        SafetyFlag.CANNOT_SELL_ALL,
        SafetyFlag.OWNER_CHANGE_BALANCE,
    }
)


class ScreenConfig(BaseModel):
    """Pool and token filters. A token must pass all of them to be tradable."""

    model_config = _STRICT

    min_liquidity_usd: Annotated[float, Field(gt=0)]
    min_volume_h24_usd: Annotated[float, Field(ge=0)]
    min_txns_h1: Annotated[int, Field(ge=0)]
    min_pool_age_minutes: Annotated[float, Field(ge=0)]
    min_holder_count: Annotated[int, Field(ge=0)]
    max_buy_tax_pct: Annotated[float, Field(ge=0, le=100)]
    max_sell_tax_pct: Annotated[float, Field(ge=0, le=100)]
    max_top10_holder_pct: Pct
    max_owner_pct: Annotated[float, Field(ge=0, le=100)]
    max_creator_pct: Annotated[float, Field(ge=0, le=100)]
    max_safety_report_age_minutes: Annotated[float, Field(gt=0)]
    max_price_source_deviation_pct: Pct
    forbidden_flags: frozenset[SafetyFlag]
    allowed_quote_tokens: frozenset[Address]

    @field_validator("forbidden_flags", mode="before")
    @classmethod
    def _flags(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("forbidden_flags must be a list")
        return frozenset(SafetyFlag(x) for x in v)

    @field_validator("allowed_quote_tokens", mode="before")
    @classmethod
    def _quotes(cls, v: object) -> object:
        if not isinstance(v, list) or not v:
            raise ValueError("allowed_quote_tokens must be a non-empty list")
        return frozenset(v)

    @model_validator(mode="after")
    def _mandatory(self) -> ScreenConfig:
        missing = MANDATORY_FORBIDDEN_FLAGS - self.forbidden_flags
        if missing:
            raise ValueError(f"forbidden_flags must include {sorted(missing)}")
        return self


class RiskConfig(BaseModel):
    model_config = _STRICT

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
    max_mark_age_minutes: Annotated[float, Field(gt=0)]
    screens: ScreenConfig

    @model_validator(mode="after")
    def _consistent(self) -> RiskConfig:
        if self.max_position_pct > self.max_total_exposure_pct:
            raise ValueError("max_position_pct must not exceed max_total_exposure_pct")
        if self.max_daily_loss_pct > self.max_drawdown_pct:
            raise ValueError("max_daily_loss_pct must not exceed max_drawdown_pct")
        return self


PosFloat = Annotated[float, Field(gt=0)]
PosInt = Annotated[int, Field(ge=1)]


class SourceConfig(BaseModel):
    model_config = _STRICT

    base_url: HttpUrl
    requests_per_minute: PosFloat
    burst: PosInt


class DexScreenerConfig(SourceConfig):
    max_pairs_per_request: PosInt


class RpcConfig(SourceConfig):
    max_batch: PosInt
    max_multicall: PosInt


class RetryConfig(BaseModel):
    model_config = _STRICT

    attempts: PosInt
    backoff_seconds: Annotated[float, Field(ge=0)]


class HttpConfig(BaseModel):
    model_config = _STRICT

    timeout_seconds: PosFloat
    user_agent: Annotated[str, Field(min_length=1)]
    retry: RetryConfig


class SnapshotConfig(BaseModel):
    model_config = _STRICT

    latency_budget_ms: PosFloat


class DiscoveryConfig(BaseModel):
    model_config = _STRICT

    pages_per_feed: PosInt
    max_candidates: PosInt


class DataConfig(BaseModel):
    """Operational settings for read-only data sources (config/data.yaml)."""

    model_config = _STRICT

    http: HttpConfig
    geckoterminal: SourceConfig
    dexscreener: DexScreenerConfig
    goplus: SourceConfig
    honeypot: SourceConfig
    base_rpc: RpcConfig
    snapshot: SnapshotConfig
    discovery: DiscoveryConfig


class HaircutConfig(BaseModel):
    model_config = _STRICT
    mev_bps: Annotated[float, Field(ge=0, lt=10_000)]
    latency_drift_bps: Annotated[float, Field(ge=0, lt=10_000)]


class GasConfig(BaseModel):
    model_config = _STRICT
    usd_per_swap: Annotated[float, Field(ge=0)]


class ConcentratedConfig(BaseModel):
    model_config = _STRICT
    bitmap_words_each_side: PosInt


class LedgerConfig(BaseModel):
    model_config = _STRICT
    path: Annotated[str, Field(min_length=1)]


class ExecutionConfig(BaseModel):
    """Paper fill model assumptions (config/execution.yaml)."""

    model_config = _STRICT

    @field_validator("validated_factories", mode="before")
    @classmethod
    def _factories(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("validated_factories must be a list")
        return frozenset(v)

    validated_factories: frozenset[Address]
    haircuts: HaircutConfig
    gas: GasConfig
    concentrated: ConcentratedConfig
    ledger: LedgerConfig


def _parse[M: BaseModel](model: type[M], text: str) -> M:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{model.__name__} must be a YAML mapping")
    try:
        return model.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(str(e)) from e


def _read(path: Path | str) -> str:
    p = Path(path)
    try:
        return p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e}") from e


def parse_risk_config(text: str) -> RiskConfig:
    return _parse(RiskConfig, text)


def load_risk_config(path: Path | str) -> RiskConfig:
    return parse_risk_config(_read(path))


def parse_data_config(text: str) -> DataConfig:
    return _parse(DataConfig, text)


def load_data_config(path: Path | str) -> DataConfig:
    return parse_data_config(_read(path))


def parse_execution_config(text: str) -> ExecutionConfig:
    return _parse(ExecutionConfig, text)


def load_execution_config(path: Path | str) -> ExecutionConfig:
    return parse_execution_config(_read(path))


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
