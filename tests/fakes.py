"""Test doubles: a controllable clock and a fake Base chain that speaks JSON-RPC
batches and Multicall3.aggregate3. The ABI codec here is written independently of
src/ so the two check each other."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

from basebot.constants import (
    MULTICALL3,
    SEL_AGGREGATE3,
    SEL_DECIMALS,
    SEL_FACTORY,
    SEL_FEE,
    SEL_GET_RESERVES,
    SEL_LIQUIDITY,
    SEL_SLOT0,
    SEL_STABLE,
    SEL_TICK_BITMAP,
    SEL_TICK_SPACING,
    SEL_TICKS,
    SEL_TOKEN0,
    SEL_TOKEN1,
    UNISWAP_V2_FACTORY,
)

W = 32


class FakeClock:
    def __init__(self, now: datetime) -> None:
        self._now = now
        self.mono = 0.0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self.mono

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self._now += timedelta(seconds=seconds)


def word(n: int) -> str:
    return f"{n % (1 << 256):064x}"


def ret(*ints: int) -> str:
    return "0x" + "".join(word(i) for i in ints)


def addr_word(a: str) -> str:
    return "0x" + a.removeprefix("0x").rjust(64, "0")


def decode_call3(calldata: str) -> list[tuple[str, str]]:
    assert calldata.startswith(SEL_AGGREGATE3)
    b = bytes.fromhex(calldata[len(SEL_AGGREGATE3) :])

    def at(i: int) -> int:
        return int.from_bytes(b[i : i + W], "big")

    arr = at(0)
    n = at(arr)
    base = arr + W
    out = []
    for i in range(n):
        t = base + at(base + i * W)
        target = "0x" + b[t + 12 : t + W].hex()
        assert at(t + W) == 1  # allowFailure
        boff = t + at(t + 2 * W)
        ln = at(boff)
        out.append((target, "0x" + b[boff + W : boff + W + ln].hex()))
    return out


def encode_result3(results: list[tuple[bool, bytes]]) -> str:
    tuples = []
    for ok, data in results:
        pad = data + bytes(-len(data) % W)
        tuples.append(
            (1 if ok else 0).to_bytes(W, "big")
            + (2 * W).to_bytes(W, "big")
            + len(data).to_bytes(W, "big")
            + pad
        )
    head = W.to_bytes(W, "big") + len(results).to_bytes(W, "big")
    offs, pos = b"", len(results) * W
    for t in tuples:
        offs += pos.to_bytes(W, "big")
        pos += len(t)
    return "0x" + (head + offs + b"".join(tuples)).hex()


class FakeChain:
    """`contracts[(address, calldata)]` = hex return value; missing means revert.
    `handlers[address]` = fn(calldata) -> hex or None (revert), for computed answers."""

    def __init__(self, contracts: Mapping[tuple[str, str], str], block: int = 1000) -> None:
        self.contracts = dict(contracts)
        self.handlers: dict[str, Any] = {}
        self.block = block
        self.requests: list[Any] = []
        self.fail_next: Exception | None = None

    def answer(self, to: str, data: str) -> str | None:
        if to in self.handlers:
            return self.handlers[to](data)  # type: ignore[no-any-return]
        return self.contracts.get((to, data))

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        raise AssertionError("FakeChain only handles RPC POSTs")

    def post_json(self, url: str, body: Any) -> Any:
        if self.fail_next:
            e, self.fail_next = self.fail_next, None
            raise e
        self.requests.append(body)
        out = []
        for req in body:
            if req["method"] == "eth_blockNumber":
                out.append({"jsonrpc": "2.0", "id": req["id"], "result": hex(self.block)})
                continue
            call = req["params"][0]
            to, data = call["to"], call["data"]
            if to == MULTICALL3 and data.startswith(SEL_AGGREGATE3):
                res = []
                for target, sub in decode_call3(data):
                    v = self.answer(target, sub)
                    res.append((v is not None, bytes.fromhex(v[2:]) if v else b""))
                out.append({"jsonrpc": "2.0", "id": req["id"], "result": encode_result3(res)})
            elif (v := self.answer(to, data)) is not None:
                out.append({"jsonrpc": "2.0", "id": req["id"], "result": v})
            else:
                out.append(
                    {"jsonrpc": "2.0", "id": req["id"], "error": {"code": 3, "message": "revert"}}
                )
        return out


# ---- a standard fake Base: one v2 pool, one CL pool with a [-100, 100) position --------

UNI_V3_FACTORY = "0x33128a8fc17869897dce68ed026d694621f6fdfd"
ROGUE_FACTORY = "0x" + "6" * 40
WETH = "0x4200000000000000000000000000000000000006"
MEME = "0x" + "9" * 40
POOL_V2 = "0x" + "a" * 40
POOL_CL = "0x" + "b" * 40
POOL_ROGUE = "0x" + "e" * 40
CL_L = 10**21
CL_SPACING = 10


def bitmap_arg(word_pos: int) -> str:
    return SEL_TICK_BITMAP + word(word_pos)


def ticks_arg(t: int) -> str:
    return SEL_TICKS + word(t)


def standard_contracts(
    v2_reserves: tuple[int, int] = (5_000 * 10**18, 1_000 * 10**18),
) -> dict[tuple[str, str], str]:
    """v2 pool MEME/WETH at 0.2 WETH per MEME; CL pool WETH/MEME at price 1."""
    c: dict[tuple[str, str], str] = {
        (POOL_V2, SEL_GET_RESERVES): ret(v2_reserves[0], v2_reserves[1], 0),
        (POOL_V2, SEL_TOKEN0): addr_word(MEME),
        (POOL_V2, SEL_TOKEN1): addr_word(WETH),
        (POOL_V2, SEL_STABLE): ret(0),
        (POOL_V2, SEL_FACTORY): addr_word(UNISWAP_V2_FACTORY),
        (POOL_CL, SEL_SLOT0): ret(2**96, 0, 0, 0, 0, 0, 1),
        (POOL_CL, SEL_LIQUIDITY): ret(CL_L),
        (POOL_CL, SEL_TOKEN0): addr_word(WETH),
        (POOL_CL, SEL_TOKEN1): addr_word(MEME),
        (POOL_CL, SEL_FACTORY): addr_word(UNI_V3_FACTORY),
        (POOL_CL, SEL_FEE): ret(3000),  # 30 bps
        (POOL_CL, SEL_TICK_SPACING): ret(CL_SPACING),
        (POOL_ROGUE, SEL_GET_RESERVES): ret(10**21, 10**21, 0),
        (POOL_ROGUE, SEL_TOKEN0): addr_word(MEME),
        (POOL_ROGUE, SEL_TOKEN1): addr_word(WETH),
        (POOL_ROGUE, SEL_FACTORY): addr_word(ROGUE_FACTORY),
        (MEME, SEL_DECIMALS): ret(18),
        (WETH, SEL_DECIMALS): ret(18),
    }
    # tick bitmap: initialized ticks -100 (compressed -10 -> word -1, bit 246) and 100
    # (compressed 10 -> word 0, bit 10); every other word in range is empty.
    for w in range(-3, 4):
        c[(POOL_CL, bitmap_arg(w))] = ret(0)
    c[(POOL_CL, bitmap_arg(-1))] = ret(1 << 246)
    c[(POOL_CL, bitmap_arg(0))] = ret(1 << 10)
    c[(POOL_CL, ticks_arg(-100))] = ret(CL_L, CL_L)  # gross, net(+L at lower)
    c[(POOL_CL, ticks_arg(100))] = ret(CL_L, -CL_L)  # net(-L at upper)
    return c
