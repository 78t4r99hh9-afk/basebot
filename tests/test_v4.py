"""Uniswap v4 support: pool ids, PoolKey lookup, StateView state, V4Quoter fills."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import pytest

from basebot.config import (
    ExecutionConfig,
    load_data_config,
    load_execution_config,
)
from basebot.constants import (
    NATIVE_ETH,
    SEL_V4_GET_LIQUIDITY,
    SEL_V4_GET_SLOT0,
    SEL_V4_POOL_KEYS,
    SEL_V4_QUOTE_EXACT_IN,
    V4_DYNAMIC_FEE_FLAG,
    V4_POSITION_MANAGER,
    V4_QUOTER,
    V4_STATE_VIEW,
)
from basebot.data import parse as P
from basebot.data.http import RateLimiter
from basebot.data.models import PoolKind, Window
from basebot.data.rpc import BaseRpcClient
from basebot.data.snapshot import PoolSnapshot
from basebot.execution.quote import QuoteError, Quoter
from basebot.research.costs import cost_bps_per_side
from basebot.types import is_v4_pool_id, normalize_pool_id
from tests.conftest import REPO
from tests.fakes import MEME, FakeChain, FakeClock, ret, word

DATA = load_data_config(REPO / "config/data.yaml")
EX = load_execution_config(REPO / "config/execution.yaml")
NOW = datetime(2026, 11, 30, 12, tzinfo=UTC)
POOL = "0x" + "5" * 64
KEYLESS = "0x" + "6" * 64
DYNAMIC = "0x" + "7" * 64
HOOK = "0x" + "4" * 40
MEME_PER_ETH = 5000.0
FEE_PIPS = 3000  # 30 bps
ETH_USD = 3000.0


def key_words(fee: int, hooks: str) -> str:
    return ret(0, int(MEME, 16), fee, 60, int(hooks, 16))


def prefix_arg(pool: str) -> str:
    return SEL_V4_POOL_KEYS + pool[2:52].ljust(64, "0")


class V4World:
    def __init__(self, hooks: str = HOOK, block_sells: bool = False) -> None:
        sqrt = int(math.sqrt(MEME_PER_ETH) * 2**96)
        self.chain = FakeChain(
            {
                (V4_POSITION_MANAGER, prefix_arg(POOL)): key_words(FEE_PIPS, hooks),
                (V4_POSITION_MANAGER, prefix_arg(KEYLESS)): ret(0, 0, 0, 0, 0),
                (V4_POSITION_MANAGER, prefix_arg(DYNAMIC)): key_words(V4_DYNAMIC_FEE_FLAG, hooks),
                (MEME, "0x313ce567"): ret(18),
            }
        )
        for pid in (POOL, DYNAMIC):
            self.chain.contracts[(V4_STATE_VIEW, SEL_V4_GET_SLOT0 + pid[2:])] = ret(
                sqrt, 85171, 0, FEE_PIPS
            )
            self.chain.contracts[(V4_STATE_VIEW, SEL_V4_GET_LIQUIDITY + pid[2:])] = ret(10**24)
        self.block_sells = block_sells
        self.quotes: list[dict[str, Any]] = []
        self.chain.handlers[V4_QUOTER] = self.quoter

    def quoter(self, data: str) -> str | None:
        assert data.startswith(SEL_V4_QUOTE_EXACT_IN)
        w = [int(data[10 + 64 * i : 74 + 64 * i], 16) for i in range((len(data) - 10) // 64)]
        q = {
            "offset": w[0],
            "c0": w[1],
            "c1": w[2],
            "fee": w[3],
            "ts": w[4],
            "hooks": w[5],
            "zfo": bool(w[6]),
            "amount": w[7],
            "hookdata_offset": w[8],
            "hookdata_len": w[9],
        }
        self.quotes.append(q)
        if self.block_sells and not q["zfo"]:  # selling MEME (currency1) for ETH
            return None
        mult = MEME_PER_ETH if q["zfo"] else 1 / MEME_PER_ETH
        return "0x" + word(int(q["amount"] * mult * 0.997)) + word(100_000)

    def rpc(self) -> BaseRpcClient:
        clk = FakeClock(NOW)
        return BaseRpcClient(DATA.base_rpc, self.chain, RateLimiter(10**6, 10**6, clk))


def snapshot() -> PoolSnapshot:
    px_native = 1 / MEME_PER_ETH
    return PoolSnapshot(
        pool=POOL,
        token=MEME,
        quote_token=NATIVE_ETH,
        symbol="MEME",
        kind=PoolKind.V4,
        observed_at=NOW,
        block=1,
        price_usd=px_native * ETH_USD,
        price_native_dex=px_native,
        price_native_chain=px_native,
        price_deviation_pct=0.0,
        liquidity_usd=1_000_000.0,
        fdv_usd=None,
        created_at=NOW,
        volume_usd={Window.H24: 1e6},
        price_change_pct={},
        buys={},
        sells={},
        state=None,
        issues=(),
    )


# ---- ids and addresses ------------------------------------------------------------------


def test_pool_ids() -> None:
    assert normalize_pool_id(POOL.upper().replace("0X", "0x")) == POOL
    assert is_v4_pool_id(POOL) and not is_v4_pool_id(MEME)
    with pytest.raises(ValueError):
        normalize_pool_id("0x" + "5" * 50)


def test_int_to_address() -> None:
    assert P.int_to_address(0) == NATIVE_ETH
    assert P.int_to_address(int(MEME, 16)) == MEME
    with pytest.raises(P.ParseError):
        P.int_to_address(1 << 160)


# ---- describe and state ----------------------------------------------------------------------


def test_describe_v4_pools() -> None:
    w = V4World()
    infos, errs = w.rpc().describe_many([POOL, KEYLESS, DYNAMIC])
    i = infos[POOL]
    assert i.kind is PoolKind.V4 and i.token0 == NATIVE_ETH and i.token1 == MEME
    assert i.decimals0 == 18 and i.decimals1 == 18  # native ETH needs no decimals() call
    assert i.fee_bps == 30 and not i.dynamic_fee and i.hooks == HOOK and i.tick_spacing == 60
    assert "needs eth_getLogs" in errs[KEYLESS]
    d = infos[DYNAMIC]
    assert d.dynamic_fee and d.fee_bps is None


def test_v4_state_and_price() -> None:
    w = V4World()
    rpc = w.rpc()
    infos, _ = rpc.describe_many([POOL])
    st = rpc.read_states([infos[POOL]])[POOL]
    assert st.lp_fee_bps == 30
    assert st.price_of(MEME) == pytest.approx(1 / MEME_PER_ETH, rel=1e-9)


# ---- quoting -------------------------------------------------------------------------------------


def _quoter(w: V4World, ex: ExecutionConfig = EX) -> tuple[Quoter, Any]:
    rpc = w.rpc()
    infos, _ = rpc.describe_many([POOL, DYNAMIC])
    return Quoter(rpc, ex, FakeClock(NOW)), infos


def test_v4_buy_uses_quoter_and_checks_the_sell_back() -> None:
    w = V4World()
    q, infos = _quoter(w)
    fq = q.quote_buy(snapshot(), infos[POOL], 100.0, 0.0)
    assert fq.fee_bps == 30 and fq.kind is PoolKind.V4
    assert len(w.quotes) == 2  # the buy, then a simulated sell of what it would receive
    buy, back = w.quotes
    assert buy["zfo"] and not back["zfo"]  # ETH (currency0) in, then MEME back out
    expected_tokens = 100.0 / ETH_USD * MEME_PER_ETH * 0.997
    assert fq.amount_out_sim == pytest.approx(expected_tokens, rel=1e-6)
    # calldata: PoolKey, direction, amount, and an empty hookData at offset 8 words
    assert buy["offset"] == 32 and buy["c0"] == 0 and buy["c1"] == int(MEME, 16)
    assert buy["fee"] == FEE_PIPS and buy["ts"] == 60 and buy["hooks"] == int(HOOK, 16)
    assert buy["hookdata_offset"] == 8 * 32 and buy["hookdata_len"] == 0
    cost = 30 + 70 + 10  # fee + haircuts + gas on $100; impact ~0 here
    assert fq.total_cost_bps == pytest.approx(cost, abs=1)


def test_dynamic_fee_key_is_sent_as_the_flag() -> None:
    w = V4World()
    q, infos = _quoter(w)
    snap = snapshot().model_copy(update={"pool": DYNAMIC})
    fq = q.quote_buy(snap, infos[DYNAMIC], 100.0, 0.0)
    assert w.quotes[0]["fee"] == V4_DYNAMIC_FEE_FLAG
    assert fq.fee_bps == 30  # reported from slot0's current lpFee


def test_buy_refused_when_a_hook_blocks_selling() -> None:
    w = V4World(block_sells=True)
    q, infos = _quoter(w)
    with pytest.raises(QuoteError, match="sell-back"):
        q.quote_buy(snapshot(), infos[POOL], 100.0, 0.0)


def test_sell_quote_reports_revert() -> None:
    w = V4World(block_sells=True)
    q, infos = _quoter(w)
    with pytest.raises(QuoteError, match="v4 quote failed"):
        q.quote_sell(snapshot(), infos[POOL], 1000.0, 0.0, 0.12)


def test_hooks_policy() -> None:
    strict = EX.model_copy(update={"v4": EX.v4.model_copy(update={"allow_hooked": False})})
    q, infos = _quoter(V4World(), strict)
    with pytest.raises(QuoteError, match="hooks"):
        q.quote_buy(snapshot(), infos[POOL], 100.0, 0.0)
    allowed = strict.model_copy(
        update={"v4": strict.v4.model_copy(update={"allowed_hooks": frozenset({HOOK})})}
    )
    q2, infos2 = _quoter(V4World(), allowed)
    assert q2.quote_buy(snapshot(), infos2[POOL], 100.0, 0.0).fee_bps == 30
    q3, infos3 = _quoter(V4World(hooks=NATIVE_ETH), strict)  # hookless always allowed
    assert q3.quote_buy(snapshot(), infos3[POOL], 100.0, 0.0).fee_bps == 30


# ---- research costs ----------------------------------------------------------------------


def test_measured_round_trip_cost_wins_when_worse() -> None:
    model = cost_bps_per_side(30, 1_000_000, 100, EX)
    assert cost_bps_per_side(30, 1_000_000, 100, EX, measured_roundtrip_bps=20) == model
    hooked = cost_bps_per_side(30, 1_000_000, 100, EX, measured_roundtrip_bps=600)
    assert hooked == pytest.approx(600 / 2 + 70 + 10)
