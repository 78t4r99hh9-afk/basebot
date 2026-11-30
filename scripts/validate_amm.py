"""Compare basebot's AMM simulation with on-chain quoter contracts (read-only eth_call).

Usage: .venv/bin/python scripts/validate_amm.py

For each discovered pool, side and size, prints the simulated output (after LP fee,
before tax and paper haircuts) next to the DEX's own quote. Positive diff means the
simulation is optimistic (dangerous), negative means conservative.

Pool state and quote are read in separate requests, so busy pools can show a few bps
of drift. The Slipstream quoter looks pools up by (tokens, tickSpacing) in the v1
factory, so rows marked * (factories not in validated_factories) may compare against
a different pool and are not meaningful.
"""

from __future__ import annotations

import time

from basebot.clock import SystemClock
from basebot.config import load_data_config, load_execution_config, load_risk_config
from basebot.constants import AERODROME_FACTORY, HEX_BASE, Q96
from basebot.data.http import HttpxTransport
from basebot.data.models import PoolInfo, PoolKind, PoolState
from basebot.data.rpc import Call, arg_word, words
from basebot.data.wiring import DataStack, build_stack
from basebot.execution.amm import InsufficientLiquidity, cl_amount_out, v2_amount_out
from basebot.scan import discover

UNI_V3_FACTORY = "0x33128a8fc17869897dce68ed026d694621f6fdfd"
PANCAKE_V3_FACTORY = "0x0bfbcf9fa4f9c56b0f40a671ad40e0805a091865"
UNI_V3_QUOTER = "0x3d4e44eb1374240ce5f1b871ab261cd16335b76a"
SLIPSTREAM_QUOTER = "0x254cf9e1e6e233aa1ac962cb9b05b2cfeaae15b0"
PANCAKE_QUOTER = "0xb048bbc1ee6b733fffcfb9e9cef7375518e25997"
UNI_V2_ROUTER = "0x4752ba5dbc23f44d87826276bf6fd6b1c372ad24"
SEL_AERO_GET_AMOUNT_OUT = "0xf140a35a"  # getAmountOut(uint256,address)
SEL_V2_GET_AMOUNTS_OUT = "0xd06ca61f"  # getAmountsOut(uint256,address[])
SEL_QUOTE_FEE = "0xc6a5026a"  # quoteExactInputSingle((addr,addr,uint256,uint24,uint160))
SEL_QUOTE_TS = "0x9e7defe6"  # quoteExactInputSingle((addr,addr,uint256,int24,uint160))
SIZES_USD = (100, 5_000, 50_000)
PACE_S = 0.7  # stay under the public RPC rate limit


def addr(a: str) -> str:
    return arg_word(int(a, HEX_BASE))


def onchain_call(info: PoolInfo, tin: str, tout: str, raw_in: int) -> tuple[str, str]:
    if info.kind is PoolKind.V2_VOLATILE:
        if info.factory == AERODROME_FACTORY:
            return info.pool, SEL_AERO_GET_AMOUNT_OUT + arg_word(raw_in) + addr(tin)
        path = arg_word(64) + arg_word(2) + addr(tin) + addr(tout)
        return UNI_V2_ROUTER, SEL_V2_GET_AMOUNTS_OUT + arg_word(raw_in) + path
    fee_pips = round((info.fee_bps or 0) * 100)
    if info.factory == UNI_V3_FACTORY:
        q, sel, last = UNI_V3_QUOTER, SEL_QUOTE_FEE, fee_pips
    elif info.factory == PANCAKE_V3_FACTORY:
        q, sel, last = PANCAKE_QUOTER, SEL_QUOTE_FEE, fee_pips
    else:
        q, sel, last = SLIPSTREAM_QUOTER, SEL_QUOTE_TS, info.tick_spacing or 0
    args = addr(tin) + addr(tout) + arg_word(raw_in) + arg_word(last) + arg_word(0)
    return q, sel + args


def simulate(
    stack: DataStack, info: PoolInfo, st: PoolState, raw_in: int, zfo: bool, words_side: int
) -> float:
    fee = info.fee_bps or 0.0
    if info.kind is PoolKind.V2_VOLATILE:
        assert st.reserve0 is not None and st.reserve1 is not None
        r_in, r_out = (st.reserve0, st.reserve1) if zfo else (st.reserve1, st.reserve0)
        return v2_amount_out(raw_in, r_in, r_out, fee)
    assert st.sqrt_price_x96 and st.liquidity is not None and st.tick is not None
    ticks = stack.rpc.read_ticks(info, st.tick, words_side)
    sw = cl_amount_out(raw_in, st.sqrt_price_x96 / Q96, st.liquidity, st.tick, ticks, zfo, fee)
    return sw.amount_out


def main() -> None:
    data = load_data_config("config/data.yaml")
    risk = load_risk_config("config/risk.yaml")
    ex = load_execution_config("config/execution.yaml")
    stack = build_stack(data, risk, HttpxTransport(data.http), SystemClock(), sleep=time.sleep)
    disc = discover(stack.gecko, 1, risk.screens.allowed_quote_tokens)
    pools = [p.pool for p in disc.pools[: data.discovery.max_candidates]]
    stack.snapshots.prepare(pools, {p.pool: p.created_at for p in disc.pools})
    snaps = stack.snapshots.build(pools).snapshots
    print(
        f"{'sym':<9}{'kind':<14}{'side':<5}{'usd':>7}  {'sim out':>13} {'on-chain':>13}  diff bps"
    )
    for p in pools:
        s, info = snaps[p], stack.snapshots.infos.get(p)
        if not info or not s.token or not s.quote_token or not s.price_usd:
            continue
        if info.kind not in (PoolKind.V2_VOLATILE, PoolKind.CONCENTRATED) or not s.price_native_dex:
            continue
        time.sleep(PACE_S)
        st = stack.rpc.read_states([info]).get(p)
        if st is None:
            continue
        quote_usd = s.price_usd / s.price_native_dex
        mark = "" if info.factory in ex.validated_factories else "*"
        for side in ("buy", "sell"):
            tin, tout = (s.quote_token, s.token) if side == "buy" else (s.token, s.quote_token)
            zfo = tin == info.token0
            dec_in = info.decimals0 if zfo else info.decimals1
            for usd in SIZES_USD:
                human = usd / quote_usd if side == "buy" else usd / s.price_usd
                raw_in = int(human * 10**dec_in)
                head = f"{(s.symbol[:7] + mark):<9}{info.kind:<14}{side:<5}{usd:>7}  "
                time.sleep(PACE_S)
                try:
                    sim = simulate(
                        stack, info, st, raw_in, zfo, ex.concentrated.bitmap_words_each_side
                    )
                except InsufficientLiquidity as e:
                    print(head + f"sim refused: {e}")
                    continue
                to, calldata = onchain_call(info, tin, tout, raw_in)
                r = stack.rpc.batch([Call("eth_call", to, calldata)], block=True)[0]
                if not r.ok or r.value is None:
                    print(head + f"{sim:>13.6g} {'reverted':>13}")
                    continue
                w = words(r.value)
                chain = w[-1] if info.kind is PoolKind.V2_VOLATILE else w[0]
                diff = (sim - chain) / chain * 10_000 if chain else float("nan")
                print(head + f"{sim:>13.6g} {chain:>13.6g}  {diff:+.2f}")
    print("* = factory not in validated_factories (comparison may be against another pool)")


if __name__ == "__main__":
    main()
