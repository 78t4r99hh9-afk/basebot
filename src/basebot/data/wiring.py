"""Builds the read-only data stack from config. One place to swap transports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from basebot.clock import Clock
from basebot.config import DataConfig, RiskConfig, SourceConfig
from basebot.data.http import RateLimiter, Retrier, Transport
from basebot.data.rpc import BaseRpcClient
from basebot.data.safety import SafetyService
from basebot.data.snapshot import SnapshotBuilder
from basebot.data.sources import (
    DexScreenerClient,
    GeckoTerminalClient,
    GoPlusClient,
    HoneypotClient,
)


@dataclass
class DataStack:
    gecko: GeckoTerminalClient
    dex: DexScreenerClient
    rpc: BaseRpcClient
    goplus: GoPlusClient
    honeypot: HoneypotClient
    safety: SafetyService
    snapshots: SnapshotBuilder


def build_stack(
    data: DataConfig,
    risk: RiskConfig,
    transport: Transport,
    clock: Clock,
    sleep: Callable[[float], None] | None,
) -> DataStack:
    """`sleep` lets slow paths wait on rate limits and retry; None disables waiting."""

    def lim(cfg: SourceConfig) -> RateLimiter:
        return RateLimiter.for_source(cfg, clock, sleep)

    retry = Retrier(data.http.retry, sleep)
    gecko = GeckoTerminalClient(data.geckoterminal, transport, lim(data.geckoterminal), retry)
    dex = DexScreenerClient(data.dexscreener, transport, lim(data.dexscreener))
    rpc = BaseRpcClient(data.base_rpc, transport, lim(data.base_rpc), retry)
    goplus = GoPlusClient(data.goplus, transport, lim(data.goplus), retry)
    honeypot = HoneypotClient(data.honeypot, transport, lim(data.honeypot), retry)
    safety = SafetyService([goplus.token_security, honeypot.check], clock, risk.screens)
    snaps = SnapshotBuilder(dex, rpc, clock, data.snapshot, risk.screens)
    return DataStack(gecko, dex, rpc, goplus, honeypot, safety, snaps)
