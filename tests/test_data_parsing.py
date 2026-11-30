from __future__ import annotations

import json
import math
from typing import Any

import pytest

from basebot.config import SafetyFlag
from basebot.data import parse as P
from basebot.data.http import SourceError
from basebot.data.models import PoolInfo, PoolKind, PoolState, Window
from basebot.data.rpc import decode_aggregate3, encode_aggregate3, signed, words
from basebot.data.sources import parse_dex_pairs, parse_gecko_pools, parse_goplus, parse_honeypot
from tests.conftest import REPO, TOKEN_A, TOKEN_B
from tests.fakes import decode_call3, encode_result3, ret

FIX = json.loads((REPO / "tests/fixtures/scan_live.json").read_text())
WETH = "0x4200000000000000000000000000000000000006"


def _fixture(substr: str) -> Any:
    hits = [v for k, v in FIX.items() if substr in k]
    assert hits, substr
    return hits[0]


# ---- primitive parsers ----------------------------------------------------------


@pytest.mark.parametrize("v", [True, None, "abc", float("nan"), "inf", [], {}])
def test_num_rejects(v: object) -> None:
    with pytest.raises(P.ParseError):
        P.num(v)


def test_num_accepts() -> None:
    assert P.num("1.5") == 1.5 and P.num(2) == 2.0 and P.opt_num("") is None


def test_flag01() -> None:
    assert P.flag01("1") is True and P.flag01("0") is False and P.flag01(None) is None
    with pytest.raises(P.ParseError):
        P.flag01("yes")


def test_timestamps() -> None:
    assert P.iso_datetime("2026-10-22T02:51:49Z").tzinfo is not None
    with pytest.raises(P.ParseError):
        P.iso_datetime("2026-10-22T02:51:49")
    assert P.epoch_ms(1737996283000).year == 2025


# ---- ABI ------------------------------------------------------------------------


def test_signed_int24_tick() -> None:
    assert signed(words(ret(-887272))[0]) == -887272
    assert signed(words(ret(12345))[0]) == 12345


def test_words_rejects_misaligned() -> None:
    with pytest.raises(P.ParseError):
        words("0x1234")


def test_aggregate3_roundtrip_against_independent_codec() -> None:
    calls = [(TOKEN_A, "0x0902f1ac"), (TOKEN_B, "0x3850c7bd"), (WETH, "0x313ce567")]
    assert decode_call3(encode_aggregate3(calls)) == calls
    raw = encode_result3([(True, bytes(32)), (False, b""), (True, b"")])
    out = decode_aggregate3(raw, 3)
    assert [r.ok for r in out] == [True, False, False]  # empty returnData = failure


def test_aggregate3_rejects_wrong_count_and_truncation() -> None:
    raw = encode_result3([(True, bytes(32))])
    with pytest.raises(P.ParseError):
        decode_aggregate3(raw, 2)
    with pytest.raises(P.ParseError):
        decode_aggregate3(raw[:-40], 1)


# ---- pool price math -------------------------------------------------------------


def _info(kind: PoolKind, d0: int = 18, d1: int = 6) -> PoolInfo:
    return PoolInfo(
        pool=TOKEN_A, kind=kind, token0=TOKEN_B, token1=WETH, decimals0=d0, decimals1=d1
    )


def test_v2_price() -> None:
    st = PoolState(
        info=_info(PoolKind.V2_VOLATILE), block=1, reserve0=10**18, reserve1=2_000 * 10**6
    )
    assert st.price_of(TOKEN_B) == pytest.approx(2000)
    assert st.price_of(WETH) == pytest.approx(1 / 2000)
    assert st.price_of(TOKEN_A) is None


def test_cl_price_matches_sqrt_formula() -> None:
    # price token1/token0 in raw units = 4 -> sqrtP = 2 * 2^96; decimals equal
    st = PoolState(
        info=_info(PoolKind.CONCENTRATED, 18, 18),
        block=1,
        sqrt_price_x96=2 * 2**96,
        tick=13863,
        liquidity=10**20,
    )
    assert st.price_token1_per_token0() == pytest.approx(4)


def test_price_none_when_empty_or_unsupported() -> None:
    assert (
        PoolState(info=_info(PoolKind.V2_VOLATILE), block=1, reserve0=0, reserve1=5).price_of(
            TOKEN_B
        )
        is None
    )
    assert (
        PoolState(info=_info(PoolKind.V2_STABLE), block=1, reserve0=5, reserve1=5).price_of(TOKEN_B)
        is None
    )
    huge = PoolState(info=_info(PoolKind.V2_VOLATILE, 0, 250), block=1, reserve0=1, reserve1=1)
    p = huge.price_of(TOKEN_B)
    assert p is None or math.isfinite(p)


# ---- GeckoTerminal ----------------------------------------------------------------


def test_gecko_real_fixture_parses_v2_v3_and_v4_ids() -> None:
    d = parse_gecko_pools(_fixture("new_pools"), "new_pools")
    assert d.pools, "expected parsed pools"
    assert all(len(p.pool) in (42, 66) for p in d.pools)
    assert any(len(p.pool) == 66 for p in d.pools), "new_pools on Base are mostly v4"
    assert not d.skipped


def test_gecko_rejects_other_network_ids() -> None:
    raw = _fixture("trending_pools")
    item = json.loads(json.dumps(raw["data"][0]))
    item["relationships"]["base_token"]["data"]["id"] = "eth_" + TOKEN_A
    d = parse_gecko_pools({"data": [item]}, "trending_pools")
    assert not d.pools and d.skipped


# ---- DexScreener ---------------------------------------------------------------------


def test_dexscreener_real_fixture() -> None:
    pairs = parse_dex_pairs(_fixture("/latest/dex/pairs/base/"))
    assert len(pairs) >= 10
    p = next(iter(pairs.values()))
    assert p.price_usd > 0 and p.liquidity_usd > 0 and Window.H24 in p.volume_usd


def _ds_pair(**over: Any) -> dict[str, Any]:
    base = {
        "chainId": "base",
        "dexId": "uniswap",
        "pairAddress": TOKEN_A,
        "baseToken": {"address": TOKEN_B, "symbol": "MEME"},
        "quoteToken": {"address": WETH, "symbol": "WETH"},
        "priceUsd": "0.01",
        "priceNative": "0.000005",
        "liquidity": {"usd": 50000},
        "volume": {"h24": 1000},
        "txns": {"h1": {"buys": 3, "sells": 4}},
        "priceChange": {"h1": -2.5},
    }
    return base | over


def test_dexscreener_drops_other_chains_and_bad_rows() -> None:
    rows = [
        _ds_pair(),
        _ds_pair(chainId="ethereum", pairAddress=TOKEN_B),
        _ds_pair(pairAddress="0xnot"),
        _ds_pair(pairAddress="0x" + "e" * 40, priceUsd="NaN"),
    ]
    out = parse_dex_pairs({"pairs": rows})
    assert list(out) == [TOKEN_A]
    p = out[TOKEN_A]
    assert Window.M5 not in p.volume_usd and p.txns[Window.H1].sells == 4 and p.created_at is None


def test_dexscreener_null_pairs() -> None:
    assert parse_dex_pairs({"pairs": None}) == {}


# ---- GoPlus -----------------------------------------------------------------------------


def _gp(token: str, **fields: Any) -> dict[str, Any]:
    return {"code": 1, "message": "OK", "result": {token: fields}}


CLEAN_GP: dict[str, Any] = {
    "is_honeypot": "0",
    "cannot_buy": "0",
    "cannot_sell_all": "0",
    "is_open_source": "1",
    "is_proxy": "0",
    "is_mintable": "0",
    "hidden_owner": "0",
    "owner_change_balance": "0",
    "can_take_back_ownership": "0",
    "selfdestruct": "0",
    "external_call": "0",
    "transfer_pausable": "0",
    "is_blacklisted": "0",
    "slippage_modifiable": "0",
    "personal_slippage_modifiable": "0",
    "trading_cooldown": "0",
    "anti_whale_modifiable": "0",
    "honeypot_with_same_creator": "0",
    "buy_tax": "0.01",
    "sell_tax": "0.02",
    "owner_percent": "0.0",
    "creator_percent": "0.03",
    "holder_count": "1234",
    "dex": [{"pair": TOKEN_A}],
    "holders": [
        {
            "address": "0x000000000000000000000000000000000000dEaD",
            "percent": "0.40",
            "is_locked": 0,
        },
        {"address": TOKEN_A, "percent": "0.20", "is_locked": 0},  # the pool itself
        {"address": "0x" + "1" * 40, "percent": "0.10", "is_locked": 1},  # locked
        {"address": "0x" + "2" * 40, "percent": "0.05", "is_locked": 0},
        {"address": "0x" + "3" * 40, "percent": "0.04", "is_locked": 0},
    ],
}


def test_goplus_clean_token() -> None:
    p = parse_goplus(_gp(TOKEN_B, **CLEAN_GP), TOKEN_B)
    assert not p.flags and not p.unknown
    assert p.buy_tax_pct == pytest.approx(1) and p.sell_tax_pct == pytest.approx(2)
    assert p.top10_holder_pct == pytest.approx(9)  # burn, pool and locked excluded
    assert p.creator_pct == pytest.approx(3) and p.holder_count == 1234


def test_goplus_flags_and_unknowns() -> None:
    f = CLEAN_GP | {"is_honeypot": "1", "is_open_source": "0"}
    del f["is_blacklisted"]
    p = parse_goplus(_gp(TOKEN_B, **f), TOKEN_B)
    assert p.flags == {SafetyFlag.HONEYPOT, SafetyFlag.NOT_OPEN_SOURCE}
    assert p.unknown == {SafetyFlag.BLACKLIST}


def test_goplus_errors() -> None:
    with pytest.raises(SourceError):
        parse_goplus({"code": 2, "message": "rate"}, TOKEN_B)
    with pytest.raises(SourceError):
        parse_goplus({"code": 1, "result": {}}, TOKEN_B)
    with pytest.raises(SourceError):
        parse_goplus(_gp(TOKEN_B, **(CLEAN_GP | {"is_mintable": "maybe"})), TOKEN_B)


def test_goplus_real_fixture() -> None:
    key, raw = next((k, v) for k, v in FIX.items() if "token_security" in k and v.get("result"))
    token = key.split("contract_addresses=")[1].split()[0]
    p = parse_goplus(raw, token)
    assert p.holder_count is not None and p.top10_holder_pct is not None


# ---- Honeypot.is ----------------------------------------------------------------------


def _hp(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "chain": {"id": "8453"},
        "simulationSuccess": True,
        "honeypotResult": {"isHoneypot": False},
        "simulationResult": {"buyTax": 1.5, "sellTax": 3},
        "contractCode": {"openSource": True, "isProxy": False},
    }
    return base | over


def test_honeypot_clean() -> None:
    p = parse_honeypot(_hp())
    assert not p.flags and not p.unknown and p.sell_tax_pct == 3  # already percent


def test_honeypot_bad() -> None:
    p = parse_honeypot(_hp(simulationSuccess=False, honeypotResult={"isHoneypot": True}))
    assert {SafetyFlag.SIMULATION_FAILED, SafetyFlag.HONEYPOT} <= p.flags
    p2 = parse_honeypot(_hp(honeypotResult={}))
    assert SafetyFlag.HONEYPOT in p2.unknown


def test_honeypot_wrong_chain() -> None:
    with pytest.raises(SourceError):
        parse_honeypot(_hp(chain={"id": "1"}))


def test_goplus_top10_splits_wallets_and_contracts() -> None:
    holders = [
        {"address": "0x" + "1" * 40, "percent": "0.30", "is_contract": 1},  # staking contract
        {"address": "0x" + "2" * 40, "percent": "0.05", "is_contract": 0},
        {"address": "0x" + "3" * 40, "percent": "0.04"},  # unknown status: counted as wallet
    ]
    p = parse_goplus(_gp(TOKEN_B, **(CLEAN_GP | {"holders": holders})), TOKEN_B)
    assert p.top10_holder_pct == pytest.approx(9)
    assert p.top10_contract_pct == pytest.approx(30)
