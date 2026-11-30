"""Read-only Base JSON-RPC: eth_call and eth_blockNumber only.

No web3 dependency, no signing, no transaction submission. Pool reads go through
Multicall3.aggregate3 so any number of pools costs one eth_call. The method
allowlist below is enforced on every request.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from basebot.config import RpcConfig
from basebot.constants import (
    CALL3_HEAD_WORDS,
    HEX_BASE,
    JSONRPC_REVERT_CODE,
    MULTICALL3,
    RESULT3_HEAD_WORDS,
    SEL_AGGREGATE3,
    SEL_DECIMALS,
    SEL_GET_RESERVES,
    SEL_LIQUIDITY,
    SEL_SLOT0,
    SEL_STABLE,
    SEL_TOKEN0,
    SEL_TOKEN1,
    UINT8_RANGE,
    WORD_BITS,
    WORD_BYTES,
    WORD_HEX_CHARS,
)
from basebot.data import parse as P
from basebot.data.http import RateLimiter, SourceError, Transport
from basebot.data.models import PoolInfo, PoolKind, PoolState

ALLOWED_METHODS = frozenset({"eth_call", "eth_blockNumber"})


class UnsupportedPool(SourceError):
    """The address does not behave like any pool type this system can price."""


@dataclass(frozen=True)
class Call:
    method: str
    to: str | None = None
    data: str | None = None


@dataclass(frozen=True)
class Result:
    ok: bool
    value: str | None  # 0x-hex on success


# ---- ABI helpers ------------------------------------------------------------------------


def words(hexdata: str) -> list[int]:
    body = hexdata.removeprefix("0x")
    if not body or len(body) % WORD_HEX_CHARS:
        raise P.ParseError("ABI data is empty or not word-aligned")
    return [P.hex_int(body[i : i + WORD_HEX_CHARS]) for i in range(0, len(body), WORD_HEX_CHARS)]


def signed(word: int) -> int:
    """Interpret a 256-bit word as two's-complement int256 (ABI sign-extends int24)."""
    return word - (1 << WORD_BITS) if word >> (WORD_BITS - 1) else word


def _w(n: int) -> bytes:
    return n.to_bytes(WORD_BYTES, "big")


def _pad(b: bytes) -> bytes:
    return b + bytes(-len(b) % WORD_BYTES)


def encode_aggregate3(calls: Sequence[tuple[str, str]]) -> str:
    """Calldata for Multicall3.aggregate3 with allowFailure=true on every call."""
    tuples: list[bytes] = []
    for target, data in calls:
        payload = bytes.fromhex(data.removeprefix("0x"))
        tuples.append(
            _w(int(P.address(target), HEX_BASE))
            + _w(1)
            + _w(CALL3_HEAD_WORDS * WORD_BYTES)
            + _w(len(payload))
            + _pad(payload)
        )
    offsets, pos = [], len(calls) * WORD_BYTES
    for t in tuples:
        offsets.append(_w(pos))
        pos += len(t)
    body = _w(WORD_BYTES) + _w(len(calls)) + b"".join(offsets) + b"".join(tuples)
    return SEL_AGGREGATE3 + body.hex()


def decode_aggregate3(hexdata: str, n: int) -> list[Result]:
    """Decode (bool success, bytes returnData)[]. Empty returnData counts as failure."""
    data = bytes.fromhex(hexdata.removeprefix("0x"))

    def word(at: int) -> int:
        if at + WORD_BYTES > len(data):
            raise P.ParseError("aggregate3 result truncated")
        return int.from_bytes(data[at : at + WORD_BYTES], "big")

    base = word(0) + WORD_BYTES
    if word(base - WORD_BYTES) != n:
        raise P.ParseError("aggregate3 result length mismatch")
    out: list[Result] = []
    for i in range(n):
        t = base + word(base + i * WORD_BYTES)
        success = word(t) != 0
        b_at = t + word(t + WORD_BYTES)
        size = word(b_at)
        if word(t + WORD_BYTES) != RESULT3_HEAD_WORDS * WORD_BYTES:
            raise P.ParseError("aggregate3 unexpected tuple layout")
        ret = data[b_at + WORD_BYTES : b_at + WORD_BYTES + size]
        if len(ret) != size:
            raise P.ParseError("aggregate3 returnData truncated")
        ok = success and size > 0
        out.append(Result(ok=ok, value="0x" + ret.hex() if ok else None))
    return out


# ---- client -----------------------------------------------------------------------


class BaseRpcClient:
    def __init__(
        self,
        cfg: RpcConfig,
        transport: Transport,
        limiter: RateLimiter,
        retry: Callable[[Callable[[], Any]], Any] | None = None,
    ) -> None:
        self.cfg, self.t, self.limiter = cfg, transport, limiter
        self.retry = retry or (lambda fn: fn())
        self._info: dict[str, PoolInfo] = {}
        self._decimals: dict[str, int] = {}
        self._lock = threading.Lock()

    def batch(self, calls: Sequence[Call], block: bool) -> list[Result]:
        out: list[Result] = []
        for i in range(0, len(calls), self.cfg.max_batch):
            chunk = calls[i : i + self.cfg.max_batch]
            if block:
                out += self.retry(functools.partial(self._batch, chunk, True))
            else:
                out += self._batch(chunk, False)
        return out

    def _batch(self, calls: Sequence[Call], block: bool) -> list[Result]:
        body = []
        for i, c in enumerate(calls, 1):
            if c.method not in ALLOWED_METHODS:
                raise ValueError(f"RPC method not allowed: {c.method}")
            params: list[Any] = (
                [{"to": c.to, "data": c.data}, "latest"] if c.method == "eth_call" else []
            )
            body.append({"jsonrpc": "2.0", "id": i, "method": c.method, "params": params})
        self.limiter.acquire(block=block, n=len(calls))
        raw = self.t.post_json(str(self.cfg.base_url), body)
        if not isinstance(raw, list):
            raise SourceError(f"RPC batch returned {type(raw).__name__}, expected list")
        by_id = {r["id"]: r for r in raw if isinstance(r, dict) and isinstance(r.get("id"), int)}
        results: list[Result] = []
        for i in range(1, len(calls) + 1):
            r = by_id.get(i)
            if r is None:
                raise SourceError(f"RPC batch missing response id {i}")
            if isinstance(r.get("result"), str):
                results.append(Result(ok=True, value=r["result"]))
                continue
            err = r.get("error") or {}
            if err.get("code") == JSONRPC_REVERT_CODE:
                results.append(Result(ok=False, value=None))
            else:
                raise SourceError(f"RPC error: {err}", transient=True)
        return results

    def multicall(
        self, calls: Sequence[tuple[str, str]], block: bool, with_block_number: bool = False
    ) -> tuple[list[Result], int | None]:
        """Run sub-calls through Multicall3. Optionally returns the block number too."""
        results: list[Result] = []
        blk: int | None = None
        step = self.cfg.max_multicall
        for i in range(0, max(len(calls), 1), step):
            chunk = calls[i : i + step]
            rpc_calls = [Call("eth_call", MULTICALL3, encode_aggregate3(chunk))]
            if with_block_number and i == 0:
                rpc_calls.append(Call("eth_blockNumber"))
            res = self.batch(rpc_calls, block)
            if not res[0].ok or res[0].value is None:
                raise SourceError("Multicall3 call reverted")
            try:
                results += decode_aggregate3(res[0].value, len(chunk))
            except P.ParseError as e:
                raise SourceError(f"Multicall3 decode: {e}") from e
            if len(res) > 1 and res[1].ok and res[1].value:
                blk = P.hex_int(res[1].value.removeprefix("0x"))
        return results, blk

    # ---- static pool description (slow, cached) ---------------------------------

    def describe_many(self, pools: Sequence[str]) -> tuple[dict[str, PoolInfo], dict[str, str]]:
        todo = [p for p in pools if p not in self._info]
        errors: dict[str, str] = {}
        sels = [SEL_GET_RESERVES, SEL_SLOT0, SEL_LIQUIDITY, SEL_TOKEN0, SEL_TOKEN1, SEL_STABLE]
        if todo:
            res, _ = self.multicall([(p, s) for p in todo for s in sels], block=True)
            raw: dict[str, tuple[PoolKind, str, str]] = {}
            for k, p in enumerate(todo):
                reserves, slot0, liq, t0, t1, stable = res[k * len(sels) : (k + 1) * len(sels)]
                try:
                    if not (t0.ok and t1.ok and t0.value and t1.value):
                        raise UnsupportedPool("no token0/token1")
                    token0 = P.word_to_address(t0.value)
                    token1 = P.word_to_address(t1.value)
                    if reserves.ok:
                        is_stable = bool(stable.ok and stable.value and words(stable.value)[0])
                        kind = PoolKind.V2_STABLE if is_stable else PoolKind.V2_VOLATILE
                    elif slot0.ok and liq.ok:
                        kind = PoolKind.CONCENTRATED
                    else:
                        kind = PoolKind.UNSUPPORTED
                    raw[p] = (kind, token0, token1)
                except (SourceError, P.ParseError) as e:
                    errors[p] = str(e)
            self._load_decimals(sorted({t for _, a, b in raw.values() for t in (a, b)}))
            for p, (kind, t0a, t1a) in raw.items():
                if t0a not in self._decimals or t1a not in self._decimals:
                    errors[p] = "token decimals() unavailable"
                    continue
                info = PoolInfo(
                    pool=p,
                    kind=kind,
                    token0=t0a,
                    token1=t1a,
                    decimals0=self._decimals[t0a],
                    decimals1=self._decimals[t1a],
                )
                with self._lock:
                    self._info[p] = info
        found = {p: self._info[p] for p in pools if p in self._info}
        return found, errors

    def _load_decimals(self, tokens: Sequence[str]) -> None:
        need = [t for t in tokens if t not in self._decimals]
        if not need:
            return
        res, _ = self.multicall([(t, SEL_DECIMALS) for t in need], block=True)
        for t, r in zip(need, res, strict=True):
            if r.ok and r.value:
                try:
                    d = words(r.value)[0]
                except P.ParseError:
                    continue
                if d < UINT8_RANGE:
                    self._decimals[t] = d

    # ---- live state (hot path) ----------------------------------------------------

    def read_states(self, infos: Sequence[PoolInfo]) -> dict[str, PoolState]:
        """One HTTP request for all pools. Never waits on the rate limiter."""
        calls: list[tuple[str, str]] = []
        plan: list[tuple[PoolInfo, int]] = []
        for info in infos:
            if info.kind is PoolKind.V2_VOLATILE:
                plan.append((info, len(calls)))
                calls.append((info.pool, SEL_GET_RESERVES))
            elif info.kind is PoolKind.CONCENTRATED:
                plan.append((info, len(calls)))
                calls += [(info.pool, SEL_SLOT0), (info.pool, SEL_LIQUIDITY)]
        if not plan:
            return {}
        res, blk = self.multicall(calls, block=False, with_block_number=True)
        if blk is None:
            raise SourceError("eth_blockNumber failed")
        out: dict[str, PoolState] = {}
        for info, idx in plan:
            try:
                if info.kind is PoolKind.V2_VOLATILE:
                    r = res[idx]
                    if r.ok and r.value:
                        w = words(r.value)
                        out[info.pool] = PoolState(
                            info=info, block=blk, reserve0=w[0], reserve1=w[1]
                        )
                else:
                    s0, lq = res[idx], res[idx + 1]
                    if s0.ok and lq.ok and s0.value and lq.value:
                        w = words(s0.value)
                        out[info.pool] = PoolState(
                            info=info,
                            block=blk,
                            sqrt_price_x96=w[0],
                            tick=signed(w[1]),
                            liquidity=words(lq.value)[0],
                        )
            except (P.ParseError, IndexError):
                continue
        return out
