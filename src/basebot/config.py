"""Typed, fail-closed loader for config/risk.yaml.

Any missing key, unknown key, wrong type or out-of-range value raises
`ConfigError`. There are no defaults in code: every limit comes from the file.
"""

from __future__ import annotations

import hashlib
import json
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

from basebot.constants import HOURS_PER_DAY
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
    fail_on_unknown_flags: frozenset[SafetyFlag]
    excluded_tokens: frozenset[Address]
    allowed_quote_tokens: frozenset[Address]

    @field_validator("forbidden_flags", mode="before")
    @classmethod
    def _flags(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("forbidden_flags must be a list")
        return frozenset(SafetyFlag(x) for x in v)

    @field_validator("fail_on_unknown_flags", mode="before")
    @classmethod
    def _unknown_flags(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("fail_on_unknown_flags must be a list")
        return frozenset(SafetyFlag(x) for x in v)

    @field_validator("excluded_tokens", mode="before")
    @classmethod
    def _excluded(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("excluded_tokens must be a list")
        return frozenset(v)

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
        missing_unknown = MANDATORY_FORBIDDEN_FLAGS - self.fail_on_unknown_flags
        if missing_unknown:
            raise ValueError(f"fail_on_unknown_flags must include {sorted(missing_unknown)}")
        if not self.fail_on_unknown_flags <= self.forbidden_flags:
            raise ValueError("fail_on_unknown_flags must be a subset of forbidden_flags")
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


class V4Config(BaseModel):
    model_config = _STRICT
    allow_hooked: bool
    allowed_hooks: frozenset[Address]

    @field_validator("allowed_hooks", mode="before")
    @classmethod
    def _hooks(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("allowed_hooks must be a list")
        return frozenset(v)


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
    v4: V4Config
    ledger: LedgerConfig


NonNegFloat = Annotated[float, Field(ge=0)]
Frac = Annotated[float, Field(gt=0, lt=1)]


class Regime(StrEnum):
    UNKNOWN = "unknown"  # not enough history
    HIGH_VOL = "high_vol"
    TREND_UP = "trend_up"
    TREND_DOWN = "trend_down"
    CHOP = "chop"


class BarsConfig(BaseModel):
    model_config = _STRICT
    timeframe_minutes: PosInt


class FeaturesConfig(BaseModel):
    model_config = _STRICT
    ret_short_bars: PosInt
    ret_long_bars: PosInt
    ema_fast_bars: PosInt
    ema_slow_bars: PosInt
    vol_bars: PosInt
    volume_bars: PosInt
    volume_baseline_bars: PosInt
    efficiency_bars: PosInt
    high_bars: PosInt
    min_history_bars: PosInt

    @model_validator(mode="after")
    def _enough_history(self) -> FeaturesConfig:
        longest = max(
            self.ret_long_bars,
            self.ema_slow_bars,
            self.vol_bars,
            self.volume_baseline_bars,
            self.efficiency_bars,
            self.high_bars,
        )
        if self.min_history_bars < longest:
            raise ValueError("min_history_bars must cover the longest feature window")
        if self.ema_fast_bars >= self.ema_slow_bars:
            raise ValueError("ema_fast_bars must be shorter than ema_slow_bars")
        return self


class RegimeConfig(BaseModel):
    model_config = _STRICT
    trend_min_ema_gap_pct: NonNegFloat
    trend_min_efficiency: Annotated[float, Field(ge=0, le=1)]
    high_vol_pct_per_bar: PosFloat


class EntryConfig(BaseModel):
    model_config = _STRICT
    regimes: frozenset[Regime]
    min_volume_ratio: NonNegFloat
    min_ret_short_pct: float
    max_ret_long_pct: float
    max_drawdown_from_high_pct: PosFloat

    @field_validator("regimes", mode="before")
    @classmethod
    def _regimes(cls, v: object) -> object:
        if not isinstance(v, list) or not v:
            raise ValueError("regimes must be a non-empty list")
        return frozenset(Regime(x) for x in v)


class ExitsConfig(BaseModel):
    model_config = _STRICT
    take_profit_pct: PosFloat
    stop_loss_pct: Annotated[float, Field(gt=0, lt=100)]
    trailing_stop_pct: Annotated[float, Field(gt=0, lt=100)]
    trailing_arm_pct: NonNegFloat
    max_hold_bars: PosInt
    exit_regimes: frozenset[Regime]

    @field_validator("exit_regimes", mode="before")
    @classmethod
    def _regimes(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("exit_regimes must be a list")
        return frozenset(Regime(x) for x in v)


class SizingConfig(BaseModel):
    model_config = _STRICT
    target_position_pct: Pct


class ModelConfig(BaseModel):
    model_config = _STRICT
    features: tuple[str, ...]
    l2: NonNegFloat
    newton_iterations: PosInt

    @field_validator("features", mode="before")
    @classmethod
    def _features(cls, v: object) -> object:
        if not isinstance(v, list) or not v or len(set(v)) != len(v):
            raise ValueError("model.features must be a non-empty list without duplicates")
        return tuple(v)


class CalibrationConfig(BaseModel):
    model_config = _STRICT
    train_frac: Frac
    calibrate_frac: Frac
    embargo_bars: Annotated[int, Field(ge=0)]
    isotonic_min_block: PosInt
    reliability_bins: PosInt
    min_test_samples: PosInt
    max_ece: Annotated[float, Field(gt=0, lt=1)]
    max_age_days: PosFloat

    @model_validator(mode="after")
    def _splits(self) -> CalibrationConfig:
        if self.train_frac + self.calibrate_frac >= 1:
            raise ValueError("train_frac + calibrate_frac must leave room for a test split")
        return self


class BacktestConfig(BaseModel):
    model_config = _STRICT
    size_usd: PosFloat
    random_baseline_seed: int
    random_baseline_runs: PosInt


class ResearchConfig(BaseModel):
    model_config = _STRICT
    history_pages: PosInt
    top_pool_pages: Annotated[int, Field(ge=0)]
    artifact_path: Annotated[str, Field(min_length=1)]
    history_dir: Annotated[str, Field(min_length=1)]


def _canonical(v: object) -> object:
    """Process-independent form: sets become sorted lists (set iteration order depends
    on per-process string hash randomization), enums become their values."""
    if isinstance(v, dict):
        return {str(k): _canonical(x) for k, x in v.items()}
    if isinstance(v, set | frozenset):
        return sorted(str(_canonical(x)) for x in v)
    if isinstance(v, list | tuple):
        return [_canonical(x) for x in v]
    if isinstance(v, StrEnum):
        return v.value
    return v


class StrategyConfig(BaseModel):
    """Reflex strategy (config/strategy.yaml)."""

    model_config = _STRICT

    bars: BarsConfig
    features: FeaturesConfig
    regime: RegimeConfig
    entry: EntryConfig
    exits: ExitsConfig
    sizing: SizingConfig
    model: ModelConfig
    calibration: CalibrationConfig
    backtest: BacktestConfig
    research: ResearchConfig

    @model_validator(mode="after")
    def _consistent(self) -> StrategyConfig:
        if self.calibration.embargo_bars < self.exits.max_hold_bars:
            raise ValueError("calibration.embargo_bars must be >= exits.max_hold_bars")
        return self

    def fingerprint(self) -> str:
        """Hash of everything that affects signals and labels (not research/backtest)."""
        relevant = _canonical(self.model_dump(exclude={"research", "backtest"}))
        blob = json.dumps(relevant, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()


BRAIN_SECTION_CEILING = frozenset({"features", "regime", "entry", "exits", "model"})


class BrainConfig(BaseModel):
    """LLM research/review settings (config/brain.yaml)."""

    model_config = _STRICT

    model: Annotated[str, Field(min_length=1)]
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    max_tokens: PosInt
    max_proposals: Annotated[int, Field(ge=0)]
    allowed_sections: frozenset[str]
    max_test_window_evaluations: Annotated[int, Field(ge=0)]
    symbol_max_len: PosInt
    report_dir: Annotated[str, Field(min_length=1)]
    proposals_dir: Annotated[str, Field(min_length=1)]

    @field_validator("allowed_sections", mode="before")
    @classmethod
    def _sections(cls, v: object) -> object:
        if not isinstance(v, list):
            raise ValueError("allowed_sections must be a list")
        bad = set(v) - BRAIN_SECTION_CEILING
        if bad:
            raise ValueError(f"brain may never edit strategy sections {sorted(bad)}")
        return frozenset(v)


class AlertsConfig(BaseModel):
    model_config = _STRICT
    consecutive_errors: PosInt
    stale_data_minutes: PosFloat
    cooldown_minutes: Annotated[float, Field(ge=0)]
    webhook_env: Annotated[str, Field(min_length=1)]


class RunnerConfig(BaseModel):
    """24/7 loop settings (config/runner.yaml)."""

    model_config = _STRICT

    tick_seconds: PosFloat
    max_pools: PosInt
    rediscover_minutes: PosFloat
    safety_refresh_per_tick: Annotated[int, Field(ge=0)]
    nightly_utc_hour: Annotated[int, Field(ge=0, lt=HOURS_PER_DAY)]
    control_dir: Annotated[str, Field(min_length=1)]
    health_file: Annotated[str, Field(min_length=1)]
    log_file: Annotated[str, Field(min_length=1)]
    alerts: AlertsConfig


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


def parse_strategy_config(text: str) -> StrategyConfig:
    return _parse(StrategyConfig, text)


def load_strategy_config(path: Path | str) -> StrategyConfig:
    return parse_strategy_config(_read(path))


def parse_brain_config(text: str) -> BrainConfig:
    return _parse(BrainConfig, text)


def load_brain_config(path: Path | str) -> BrainConfig:
    return parse_brain_config(_read(path))


def parse_runner_config(text: str) -> RunnerConfig:
    return _parse(RunnerConfig, text)


def load_runner_config(path: Path | str) -> RunnerConfig:
    return parse_runner_config(_read(path))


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
