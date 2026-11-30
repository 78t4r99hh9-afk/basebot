from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

import httpx
import pytest
import yaml

from basebot.config import (
    ConfigError,
    RetryConfig,
    RiskConfig,
    SafetyFlag,
    load_data_config,
    load_risk_config,
    parse_risk_config,
)
from basebot.constants import (
    SEL_DECIMALS,
    SEL_FEE,
    SEL_GET_RESERVES,
    SEL_LIQUIDITY,
    SEL_SLOT0,
    SEL_STABLE,
    SEL_TICK_SPACING,
    SEL_TOKEN0,
    SEL_TOKEN1,
)
from basebot.data.http import (
    FixtureTransport,
    HttpxTransport,
    RateLimited,
    RateLimiter,
    Retrier,
    SourceError,
)
from basebot.data.models import PoolKind, SafetyReport
from basebot.data.rpc import BaseRpcClient, Call
from basebot.data.safety import SafetyService, merge
from basebot.data.screens import screen_token
from basebot.data.snapshot import SnapshotBuilder, SnapshotIssue
from basebot.data.sources import DexScreenerClient, SafetyPart
from basebot.data.wiring import build_stack
from basebot.scan import run_scan
from tests.conftest import NOW, REPO, RISK_YAML, TOKEN_A, TOKEN_B, TOKEN_C, TOKEN_D
from tests.fakes import FakeChain, FakeClock, addr_word, ret

DATA = load_data_config(REPO / "config/data.yaml")
RISK = load_risk_config(RISK_YAML)
WETH = "0x4200000000000000000000000000000000000006"
POOL_V2, POOL_CL, POOL_STABLE, NOT_POOL = TOKEN_A, TOKEN_B, TOKEN_C, TOKEN_D
MEME = "0x" + "9" * 40


# ---- config ---------------------------------------------------------------------


def test_data_config_loads() -> None:
    assert DATA.snapshot.latency_budget_ms == 500


def test_mandatory_forbidden_flags_cannot_be_removed() -> None:
    raw = yaml.safe_load(RISK_YAML.read_text())
    raw["screens"]["forbidden_flags"].remove("honeypot")
    with pytest.raises(ConfigError, match="honeypot"):
        parse_risk_config(yaml.safe_dump(raw))


def test_unknown_flag_name_rejected() -> None:
    raw = yaml.safe_load(RISK_YAML.read_text())
    raw["screens"]["forbidden_flags"].append("rugpull_vibes")
    with pytest.raises(ConfigError):
        parse_risk_config(yaml.safe_dump(raw))


# ---- rate limiter and retries ---------------------------------------------------------


def test_rate_limiter_bucket() -> None:
    clk = FakeClock(NOW)
    lim = RateLimiter(60, 2, clk)  # 1/s, burst 2
    assert lim.try_acquire() and lim.try_acquire() and not lim.try_acquire()
    clk.advance(1)
    assert lim.try_acquire() and not lim.try_acquire()
    with pytest.raises(RateLimited):
        lim.acquire(block=False)
    with pytest.raises(ValueError):
        lim.try_acquire(3)


def test_rate_limiter_weighted_blocking() -> None:
    clk = FakeClock(NOW)
    lim = RateLimiter(60, 5, clk, sleep=clk.advance)
    lim.acquire(block=True, n=5)
    lim.acquire(block=True, n=3)  # sleeps ~3s on the fake clock
    assert clk.mono == pytest.approx(3)


def test_retrier_transient_only() -> None:
    slept: list[float] = []
    r = Retrier(RetryConfig(attempts=3, backoff_seconds=1), slept.append)
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise SourceError("429", status=429, transient=True)
        return "ok"

    assert r(flaky) == "ok" and slept == [1, 2]

    def broken() -> str:
        raise SourceError("404", status=404)

    with pytest.raises(SourceError):
        r(broken)
    assert slept == [1, 2]  # no retry for permanent errors


def test_httpx_transport_statuses() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/429":
            return httpx.Response(429)
        if req.url.path == "/404":
            return httpx.Response(404)
        if req.url.path == "/bad":
            return httpx.Response(200, text="<html>")
        return httpx.Response(200, json={"ok": True})

    t = HttpxTransport(DATA.http, httpx.Client(transport=httpx.MockTransport(handler)))
    assert t.get_json("https://x.test/ok") == {"ok": True}
    with pytest.raises(SourceError) as e429:
        t.get_json("https://x.test/429")
    assert e429.value.transient
    with pytest.raises(SourceError) as e404:
        t.get_json("https://x.test/404")
    assert not e404.value.transient
    with pytest.raises(SourceError):
        t.get_json("https://x.test/bad")


def test_fixture_transport_never_guesses() -> None:
    with pytest.raises(SourceError, match="no recorded response"):
        FixtureTransport({}).get_json("https://x.test/a")


# ---- RPC client against a fake chain ---------------------------------------------------


def _chain() -> FakeChain:
    c: dict[tuple[str, str], str] = {
        (POOL_CL, SEL_FEE): ret(3000),
        (POOL_CL, SEL_TICK_SPACING): ret(10),
        (POOL_V2, SEL_GET_RESERVES): ret(5 * 10**18, 10**18, 0),
        (POOL_V2, SEL_TOKEN0): addr_word(MEME),
        (POOL_V2, SEL_TOKEN1): addr_word(WETH),
        (POOL_V2, SEL_STABLE): ret(0),
        (POOL_STABLE, SEL_GET_RESERVES): ret(1, 1, 0),
        (POOL_STABLE, SEL_TOKEN0): addr_word(MEME),
        (POOL_STABLE, SEL_TOKEN1): addr_word(WETH),
        (POOL_STABLE, SEL_STABLE): ret(1),
        (POOL_CL, SEL_SLOT0): ret(2**96, -50, 0, 0, 0, 0, 1),
        (POOL_CL, SEL_LIQUIDITY): ret(10**18),
        (POOL_CL, SEL_TOKEN0): addr_word(WETH),
        (POOL_CL, SEL_TOKEN1): addr_word(MEME),
        (NOT_POOL, SEL_TOKEN0): addr_word(MEME),  # has token0 only
        (MEME, SEL_DECIMALS): ret(18),
        (WETH, SEL_DECIMALS): ret(18),
    }
    return FakeChain(c, block=4242)


def _rpc(chain: FakeChain, clk: FakeClock | None = None) -> BaseRpcClient:
    clk = clk or FakeClock(NOW)
    return BaseRpcClient(DATA.base_rpc, chain, RateLimiter.for_source(DATA.base_rpc, clk))


def test_describe_many_classifies_pools() -> None:
    chain = _chain()
    rpc = _rpc(chain)
    infos, errs = rpc.describe_many([POOL_V2, POOL_CL, POOL_STABLE, NOT_POOL])
    assert infos[POOL_V2].kind is PoolKind.V2_VOLATILE
    assert infos[POOL_CL].kind is PoolKind.CONCENTRATED
    assert infos[POOL_STABLE].kind is PoolKind.V2_STABLE
    assert NOT_POOL in errs and NOT_POOL not in infos
    assert len(chain.requests) == 2  # one multicall for pools, one for decimals
    rpc.describe_many([POOL_V2])
    assert len(chain.requests) == 2  # cached


def test_read_states_single_request() -> None:
    chain = _chain()
    rpc = _rpc(chain)
    infos, _ = rpc.describe_many([POOL_V2, POOL_CL, POOL_STABLE])
    n = len(chain.requests)
    states = rpc.read_states(list(infos.values()))
    assert len(chain.requests) == n + 1
    assert set(states) == {POOL_V2, POOL_CL}  # stable pools are not read
    assert states[POOL_V2].block == 4242
    assert states[POOL_V2].price_of(MEME) == pytest.approx(0.2)
    assert states[POOL_CL].tick == -50 and states[POOL_CL].price_of(MEME) == pytest.approx(1)


def test_rpc_method_allowlist() -> None:
    rpc = _rpc(_chain())
    with pytest.raises(ValueError, match="not allowed"):
        rpc.batch([Call("eth_sendRawTransaction")], block=True)


def test_rpc_non_revert_error_raises() -> None:
    class Bad(FakeChain):
        def post_json(self, url: str, body: Any) -> Any:
            return [{"id": 1, "error": {"code": -32005, "message": "limit"}}]

    with pytest.raises(SourceError):
        _rpc(Bad({})).batch([Call("eth_blockNumber")], block=True)


def test_rpc_missing_id_raises() -> None:
    class Short(FakeChain):
        def post_json(self, url: str, body: Any) -> Any:
            return []

    with pytest.raises(SourceError, match="missing"):
        _rpc(Short({})).batch([Call("eth_blockNumber")], block=True)


def test_hot_path_never_waits() -> None:
    clk = FakeClock(NOW)
    chain = _chain()
    rpc = _rpc(chain, clk)
    infos, _ = rpc.describe_many([POOL_V2])
    rpc.limiter.tokens = 0
    with pytest.raises(RateLimited):
        rpc.read_states(list(infos.values()))


# ---- safety merge, cache, screens -------------------------------------------------------


def _part(src: str, **kw: Any) -> SafetyPart:
    p = SafetyPart(source=src)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


GOOD_GP = dict(
    buy_tax_pct=1.0,
    sell_tax_pct=1.0,
    top10_holder_pct=20.0,
    owner_pct=0.0,
    creator_pct=1.0,
    holder_count=5000,
)


def test_merge_worst_case_and_missing_sources() -> None:
    clk = FakeClock(NOW)
    gp = _part("goplus", **GOOD_GP)
    hp = _part("honeypot.is", sell_tax_pct=4.0, flags={SafetyFlag.PROXY})
    rep = merge(MEME, [gp, hp], clk)
    assert rep.sell_tax_pct == 4.0 and rep.flags == {SafetyFlag.PROXY}
    only_hp = merge(MEME, [hp], clk)
    assert SafetyFlag.HONEYPOT in only_hp.unknown  # GoPlus missing -> unknown
    only_gp = merge(MEME, [gp], clk)
    assert SafetyFlag.SIMULATION_FAILED in only_gp.flags  # no simulation -> fail


def test_screen_token_pass_and_boundaries() -> None:
    s = RISK.screens
    clk = FakeClock(NOW)
    rep = merge(MEME, [_part("goplus", **GOOD_GP), _part("honeypot.is")], clk)
    assert screen_token(rep, s, NOW).passed
    at_cap = rep.model_copy(update={"sell_tax_pct": s.max_sell_tax_pct})
    assert screen_token(at_cap, s, NOW).passed
    over = rep.model_copy(update={"sell_tax_pct": s.max_sell_tax_pct + 0.01})
    assert "sell_tax_too_high" in screen_token(over, s, NOW).reasons
    unk = rep.model_copy(update={"top10_holder_pct": None})
    assert "top10_holders_unknown" in screen_token(unk, s, NOW).reasons
    # an unknown non-mandatory flag is a warning, not a failure ...
    soft = screen_token(
        rep.model_copy(update={"unknown": frozenset({SafetyFlag.MINTABLE})}), s, NOW
    )
    assert soft.passed and "unknown:mintable" in soft.warnings
    # ... but an unknown mandatory flag still fails
    hard = screen_token(
        rep.model_copy(update={"unknown": frozenset({SafetyFlag.HONEYPOT})}), s, NOW
    )
    assert not hard.passed and "unknown:honeypot" in hard.reasons
    later = NOW + timedelta(minutes=s.max_safety_report_age_minutes + 1)
    assert "report_stale" in screen_token(rep, s, later).reasons


def test_safety_service_cache_and_errors() -> None:
    clk = FakeClock(NOW)
    calls = {"gp": 0}

    def gp(token: str) -> SafetyPart:
        calls["gp"] += 1
        return _part("goplus", **GOOD_GP)

    def hp(token: str) -> SafetyPart:
        raise SourceError("down")

    svc = SafetyService([gp, hp], clk, RISK.screens)
    rep, errs = svc.get(MEME)
    assert errs == ["down"] and SafetyFlag.SIMULATION_FAILED in rep.flags
    svc.get(MEME)
    assert calls["gp"] == 1  # cached
    clk.advance(RISK.screens.max_safety_report_age_minutes * 60 + 1)
    svc.get(MEME)
    assert calls["gp"] == 2  # refreshed when stale


# ---- snapshot builder -------------------------------------------------------------------


class StaticDex:
    def __init__(self, rows: list[dict[str, Any]], clk: FakeClock, delay: float = 0) -> None:
        self.raw = {"pairs": rows}
        self.clk, self.delay = clk, delay

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        self.clk.advance(self.delay)
        return self.raw

    def post_json(self, url: str, body: Any) -> Any:
        raise AssertionError


def _ds_row(pool: str, base: str, quote: str, price_native: str) -> dict[str, Any]:
    return {
        "chainId": "base",
        "dexId": "x",
        "pairAddress": pool,
        "baseToken": {"address": base, "symbol": "B"},
        "quoteToken": {"address": quote, "symbol": "Q"},
        "priceUsd": "1",
        "priceNative": price_native,
        "liquidity": {"usd": 100000},
        "volume": {"h24": 50000},
        "txns": {"h1": {"buys": 30, "sells": 10}},
        "pairCreatedAt": int((NOW - timedelta(days=2)).timestamp() * 1000),
    }


def _builder(
    rows: list[dict[str, Any]], delay: float = 0, risk: RiskConfig = RISK
) -> SnapshotBuilder:
    clk = FakeClock(NOW)
    dex = DexScreenerClient(
        DATA.dexscreener, StaticDex(rows, clk, delay), RateLimiter.for_source(DATA.dexscreener, clk)
    )
    b = SnapshotBuilder(dex, _rpc(_chain(), clk), clk, DATA.snapshot, risk.screens)
    b.prepare([POOL_V2, POOL_CL, POOL_STABLE])
    return b


def test_snapshot_complete_and_flipped_quote() -> None:
    rows = [_ds_row(POOL_V2, MEME, WETH, "0.2"), _ds_row(POOL_CL, WETH, MEME, "1.0")]
    batch = _builder(rows).build([POOL_V2, POOL_CL])
    v2, cl = batch.snapshots[POOL_V2], batch.snapshots[POOL_CL]
    assert v2.complete, v2.issues
    assert v2.token == MEME and v2.price_deviation_pct == pytest.approx(0)
    assert cl.token == MEME and cl.quote_token == WETH and cl.complete, cl.issues
    assert batch.within_budget


def test_snapshot_price_deviation_flagged() -> None:
    batch = _builder([_ds_row(POOL_V2, MEME, WETH, "0.25")]).build([POOL_V2])
    assert SnapshotIssue.PRICE_DEVIATION in batch.snapshots[POOL_V2].issues


def test_snapshot_issues_for_missing_and_unsupported() -> None:
    b = _builder([_ds_row(POOL_STABLE, MEME, WETH, "1")])
    batch = b.build([POOL_V2, POOL_STABLE, NOT_POOL])
    assert SnapshotIssue.DEX_MISSING in batch.snapshots[POOL_V2].issues
    assert SnapshotIssue.UNSUPPORTED_POOL in batch.snapshots[POOL_STABLE].issues
    assert SnapshotIssue.NOT_PREPARED in batch.snapshots[NOT_POOL].issues


def test_snapshot_quote_not_allowed() -> None:
    other = "0x" + "7" * 40
    batch = _builder([_ds_row(POOL_V2, MEME, other, "0.2")]).build([POOL_V2])
    s = batch.snapshots[POOL_V2]
    assert SnapshotIssue.QUOTE_NOT_ALLOWED in s.issues and s.token is None


def test_snapshot_over_budget() -> None:
    delay = DATA.snapshot.latency_budget_ms / 1000 + 0.1
    batch = _builder([_ds_row(POOL_V2, MEME, WETH, "0.2")], delay=delay).build([POOL_V2])
    assert not batch.within_budget
    assert SnapshotIssue.OVER_BUDGET in batch.snapshots[POOL_V2].issues


# ---- full offline replay of a recorded live scan ------------------------------------------


def test_replay_recorded_scan_is_deterministic() -> None:
    rec = json.loads((REPO / "tests/fixtures/scan_live.json").read_text())
    when = datetime.fromisoformat(rec["__meta__"]["recorded_at"])
    clk = FakeClock(when)
    stack = build_stack(DATA, RISK, FixtureTransport(rec), clk, sleep=clk.advance)
    try:
        report = run_scan(stack, DATA, RISK, clk)
    finally:
        stack.snapshots.close()
    assert len(report.rows) == DATA.discovery.max_candidates
    # the only acceptable describe failure: v4 pools whose key needs eth_getLogs
    assert all("v4 pool key unknown" in e for e in report.prepare_errors.values())
    assert report.warm.within_budget and not report.warm.errors
    priced = [r for r in report.rows if r.snapshot.state is not None and r.snapshot.token]
    assert priced
    for row in priced:
        s = row.snapshot
        assert s.price_deviation_pct is not None
        assert s.price_deviation_pct < RISK.screens.max_price_source_deviation_pct
    for row in report.rows:
        assert not row.result.passed or row.snapshot.complete
    # every failing row says why
    assert all(r.result.reasons for r in report.rows if not r.result.passed)
    # known-bad tokenized-stock contracts are caught as honeypots
    stock = [
        r
        for r in report.rows
        if r.snapshot.symbol.endswith("c") and r.snapshot.symbol[:-1].isupper()
    ]
    assert stock and all("flag:honeypot" in r.result.reasons for r in stock)


def test_safety_report_model_is_frozen() -> None:
    rep = merge(MEME, [], FakeClock(NOW))
    assert isinstance(rep, SafetyReport)
    with pytest.raises(Exception):  # noqa: B017
        rep.buy_tax_pct = 0


def test_read_states_skips_pools_that_revert_mid_session() -> None:
    chain = _chain()
    rpc = _rpc(chain)
    infos, _ = rpc.describe_many([POOL_V2, POOL_CL])
    del chain.contracts[(POOL_V2, SEL_GET_RESERVES)]
    del chain.contracts[(POOL_CL, SEL_LIQUIDITY)]
    assert rpc.read_states(list(infos.values())) == {}


def test_fail_on_unknown_flags_cannot_drop_mandatory() -> None:
    raw = yaml.safe_load(RISK_YAML.read_text())
    raw["screens"]["fail_on_unknown_flags"].remove("cannot_sell_all")
    with pytest.raises(ConfigError, match="fail_on_unknown_flags"):
        parse_risk_config(yaml.safe_dump(raw))
    raw2 = yaml.safe_load(RISK_YAML.read_text())
    raw2["screens"]["forbidden_flags"].remove("mintable")
    raw2["screens"]["fail_on_unknown_flags"].append("mintable")
    with pytest.raises(ConfigError, match="subset"):
        parse_risk_config(yaml.safe_dump(raw2))
