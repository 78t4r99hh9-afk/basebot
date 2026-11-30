"""Test doubles: a controllable clock and a fake Base chain that speaks JSON-RPC
batches and Multicall3.aggregate3. The ABI codec here is written independently of
src/ so the two check each other."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

from basebot.constants import MULTICALL3, SEL_AGGREGATE3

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
    """`contracts[(address, selector)]` = hex return value; missing means revert."""

    def __init__(self, contracts: Mapping[tuple[str, str], str], block: int = 1000) -> None:
        self.contracts = dict(contracts)
        self.block = block
        self.requests: list[Any] = []
        self.fail_next: Exception | None = None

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
                    v = self.contracts.get((target, sub))
                    res.append((v is not None, bytes.fromhex(v[2:]) if v else b""))
                out.append({"jsonrpc": "2.0", "id": req["id"], "result": encode_result3(res)})
            elif (to, data) in self.contracts:
                out.append(
                    {"jsonrpc": "2.0", "id": req["id"], "result": self.contracts[(to, data)]}
                )
            else:
                out.append(
                    {"jsonrpc": "2.0", "id": req["id"], "error": {"code": 3, "message": "revert"}}
                )
        return out
