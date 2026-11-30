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
    AERODROME_FACTORY,
    BITMAP_WORD_BITS,
    CALL3_HEAD_WORDS,
    HEX_BASE,
    JSONRPC_REVERT_CODE,
    MULTICALL3,
    NATIVE_ETH,
    NATIVE_ETH_DECIMALS,
    PIPS_PER_BPS,
    RESULT3_HEAD_WORDS,
    SEL_AGGREGATE3,
    SEL_DECIMALS,
    SEL_FACTORY,
    SEL_FEE,
    SEL_GET_FEE,
    SEL_GET_RESERVES,
    SEL_LIQUIDITY,
    SEL_SLOT0,
    SEL_STABLE,
    SEL_TICK_BITMAP,
    SEL_TICK_SPACING,
    SEL_TICKS,
    SEL_TOKEN0,
    SEL_TOKEN1,
    SEL_V4_GET_LIQUIDITY,
    SEL_V4_GET_SLOT0,
    SEL_V4_POOL_KEYS,
    SEL_V4_QUOTE_EXACT_IN,
    UINT8_RANGE,
    UNISWAP_V2_FACTORY,
    UNISWAP_V2_FEE_BPS,
    V4_DYNAMIC_FEE_FLAG,
    V4_POOL_KEY_PREFIX_BYTES,
    V4_POOL_KEY_WORDS,
    V4_POOL_MANAGER,
    V4_POSITION_MANAGER,
    V4_QUOTE_PARAM_WORDS,
    V4_QUOTER,
    V4_SLOT0_LP_FEE_INDEX,
    V4_STATE_VIEW,
    WORD_BITS,
    WORD_BYTES,
    WORD_HEX_CHARS,
)
from basebot.data import parse as P
from basebot.data.http import RateLimiter, SourceError, Transport
from basebot.data.models import PoolInfo, PoolKind, PoolState, TickData
from basebot.types import is_v4_pool_id

ALLOWED_METHODS = frozenset({"eth_call", "eth_blockNumber"})


class UnsupportedPool(SourceError):
    """The address does not behave like any pool type this system can price."""


class QuoteReverted(SourceError):
    """The on-chain quoter could not execute the swap (a v4 hook may block it)."""


@dataclass(frozen=True)
class Call:
    method: str
    to: str | None = None
    data: str | None = None
    at_block: int | None = None  # eth_call only: read state as of this block (None = latest)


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
    """ABI word; negative ints are two's complement (int16/int24 arguments)."""
    return (n % (1 << WORD_BITS)).to_bytes(WORD_BYTES, "big")


def arg_word(n: int) -> str:
    return _w(n).hex()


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


def _key_prefix_arg(pool_id: str, prefix_hex: int) -> str:
    """bytes25 argument: the id's first 25 bytes, left-aligned in a 32-byte word."""
    return pool_id[len("0x") :][:prefix_hex].ljust(WORD_HEX_CHARS, "0")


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
        self._decimals: dict[str, int] = {NATIVE_ETH: NATIVE_ETH_DECIMALS}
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
                [{"to": c.to, "data": c.data}, "latest" if c.at_block is None else hex(c.at_block)]
                if c.method == "eth_call"
                else []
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
        v4 = [p for p in pools if is_v4_pool_id(p) and p not in self._info]
        errors: dict[str, str] = self._describe_v4(v4) if v4 else {}
        todo = [p for p in pools if p not in self._info and not is_v4_pool_id(p)]
        sels = [
            SEL_GET_RESERVES,
            SEL_SLOT0,
            SEL_LIQUIDITY,
            SEL_TOKEN0,
            SEL_TOKEN1,
            SEL_STABLE,
            SEL_FACTORY,
            SEL_FEE,
            SEL_TICK_SPACING,
        ]
        if not todo:
            return {p: self._info[p] for p in pools if p in self._info}, errors
        res, _ = self.multicall([(p, s) for p in todo for s in sels], block=True)
        found: dict[str, dict[str, Any]] = {}
        for k, p in enumerate(todo):
            r = dict(zip(sels, res[k * len(sels) : (k + 1) * len(sels)], strict=True))
            try:
                found[p] = self._classify(r)
            except (SourceError, P.ParseError) as e:
                errors[p] = str(e)
        self._load_decimals(sorted({t for f in found.values() for t in (f["token0"], f["token1"])}))
        self._load_v2_fees(found)
        for p, f in found.items():
            if f["token0"] not in self._decimals or f["token1"] not in self._decimals:
                errors[p] = "token decimals() unavailable"
                continue
            info = PoolInfo(
                pool=p,
                decimals0=self._decimals[f["token0"]],
                decimals1=self._decimals[f["token1"]],
                **f,
            )
            with self._lock:
                self._info[p] = info
        return {p: self._info[p] for p in pools if p in self._info}, errors

    @staticmethod
    def _classify(r: dict[str, Result]) -> dict[str, Any]:
        t0, t1 = r[SEL_TOKEN0], r[SEL_TOKEN1]
        if not (t0.ok and t1.ok and t0.value and t1.value):
            raise UnsupportedPool("no token0/token1")
        out: dict[str, Any] = {
            "token0": P.word_to_address(t0.value),
            "token1": P.word_to_address(t1.value),
            "factory": None,
            "fee_bps": None,
            "tick_spacing": None,
        }
        fac = r[SEL_FACTORY]
        if fac.ok and fac.value:
            out["factory"] = P.word_to_address(fac.value)
        if r[SEL_GET_RESERVES].ok:
            st = r[SEL_STABLE]
            is_stable = bool(st.ok and st.value and words(st.value)[0])
            out["kind"] = PoolKind.V2_STABLE if is_stable else PoolKind.V2_VOLATILE
            if out["factory"] == UNISWAP_V2_FACTORY:
                out["fee_bps"] = float(UNISWAP_V2_FEE_BPS)
        elif r[SEL_SLOT0].ok and r[SEL_LIQUIDITY].ok:
            fee, ts = r[SEL_FEE], r[SEL_TICK_SPACING]
            if not (fee.ok and fee.value and ts.ok and ts.value):
                out["kind"] = PoolKind.UNSUPPORTED
            else:
                out["kind"] = PoolKind.CONCENTRATED
                out["fee_bps"] = words(fee.value)[0] / PIPS_PER_BPS
                out["tick_spacing"] = signed(words(ts.value)[0])
                if out["tick_spacing"] < 1:
                    out["kind"] = PoolKind.UNSUPPORTED
                    out["tick_spacing"] = None
        else:
            out["kind"] = PoolKind.UNSUPPORTED
        return out

    def _load_v2_fees(self, found: dict[str, dict[str, Any]]) -> None:
        """Aerodrome fees are per pool, read from its factory. Unknown stays None."""
        aero = [
            p
            for p, f in found.items()
            if f["kind"] is PoolKind.V2_VOLATILE and f["factory"] == AERODROME_FACTORY
        ]
        if not aero:
            return
        calls = [
            (AERODROME_FACTORY, SEL_GET_FEE + arg_word(int(p, HEX_BASE)) + arg_word(0))
            for p in aero
        ]
        res, _ = self.multicall(calls, block=True)
        for p, r in zip(aero, res, strict=True):
            if r.ok and r.value:
                found[p]["fee_bps"] = float(words(r.value)[0])

    def _describe_v4(self, ids: Sequence[str]) -> dict[str, str]:
        """PoolKey from the PositionManager (indexed by the id's first 25 bytes). Keys
        of pools without a PositionManager position need eth_getLogs, which the public
        RPC refuses; those pools are reported as unsupported."""
        errors: dict[str, str] = {}
        prefix_hex = V4_POOL_KEY_PREFIX_BYTES * len("00")
        calls = [
            (
                V4_POSITION_MANAGER,
                SEL_V4_POOL_KEYS + _key_prefix_arg(p, prefix_hex),
            )
            for p in ids
        ]
        res, _ = self.multicall(calls, block=True)
        keys: dict[str, list[int]] = {}
        for p, r in zip(ids, res, strict=True):
            w = words(r.value) if r.ok and r.value else []
            if len(w) < V4_POOL_KEY_WORDS or not any(w[:V4_POOL_KEY_WORDS]):
                errors[p] = "v4 pool key unknown (not in PositionManager; needs eth_getLogs)"
                continue
            keys[p] = w[:V4_POOL_KEY_WORDS]
        currencies = sorted({P.int_to_address(w[i]) for w in keys.values() for i in (0, 1)})
        self._load_decimals(currencies)
        for p, (c0w, c1w, fee, ts, hooks) in keys.items():
            c0 = P.int_to_address(c0w)
            c1 = P.int_to_address(c1w)
            if c0 not in self._decimals or c1 not in self._decimals:
                errors[p] = "currency decimals() unavailable"
                continue
            dynamic = bool(fee & V4_DYNAMIC_FEE_FLAG)
            spacing = signed(ts)
            if spacing < 1:
                errors[p] = "bad tick spacing"
                continue
            info = PoolInfo(
                pool=p,
                kind=PoolKind.V4,
                token0=c0,
                token1=c1,
                decimals0=self._decimals[c0],
                decimals1=self._decimals[c1],
                factory=V4_POOL_MANAGER,
                fee_bps=None if dynamic else fee / PIPS_PER_BPS,
                tick_spacing=spacing,
                hooks=P.int_to_address(hooks),
                dynamic_fee=dynamic,
            )
            with self._lock:
                self._info[p] = info
        return errors

    def quote_v4(
        self, info: PoolInfo, zero_for_one: bool, amount_in: int, block: bool = False
    ) -> int:
        """Exact-input quote from Uniswap's V4Quoter: simulates the real swap on-chain,
        hooks and dynamic fees included. Raises QuoteReverted if the swap would fail."""
        if info.kind is not PoolKind.V4 or info.hooks is None or info.tick_spacing is None:
            raise UnsupportedPool(f"{info.pool} is not a v4 pool")
        static_fee = round((info.fee_bps or 0) * PIPS_PER_BPS)
        fee_word = V4_DYNAMIC_FEE_FLAG if info.dynamic_fee else static_fee
        key = [
            int(info.token0, HEX_BASE),
            int(info.token1, HEX_BASE),
            fee_word,
            info.tick_spacing,
            int(info.hooks, HEX_BASE),
        ]
        params = [*key, int(zero_for_one), amount_in, V4_QUOTE_PARAM_WORDS * WORD_BYTES, 0]
        data = SEL_V4_QUOTE_EXACT_IN + arg_word(WORD_BYTES) + "".join(arg_word(x) for x in params)
        r = self.batch([Call("eth_call", V4_QUOTER, data)], block=block)[0]
        if not r.ok or r.value is None:
            raise QuoteReverted("v4 quoter reverted (a hook may block this swap)")
        return words(r.value)[0]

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
            elif info.kind is PoolKind.V4:
                plan.append((info, len(calls)))
                pid = info.pool[len("0x") :]
                calls += [
                    (V4_STATE_VIEW, SEL_V4_GET_SLOT0 + pid),
                    (V4_STATE_VIEW, SEL_V4_GET_LIQUIDITY + pid),
                ]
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
                        lp_fee = None
                        if info.kind is PoolKind.V4:
                            lp_fee = w[V4_SLOT0_LP_FEE_INDEX] / PIPS_PER_BPS
                        out[info.pool] = PoolState(
                            info=info,
                            block=blk,
                            sqrt_price_x96=w[0],
                            tick=signed(w[1]),
                            liquidity=words(lq.value)[0],
                            lp_fee_bps=lp_fee,
                        )
            except (P.ParseError, IndexError):
                continue
        return out

    # ---- concentrated-liquidity tick data (quote time) -------------------------------

    def read_ticks(self, info: PoolInfo, tick: int, words_each_side: int) -> TickData:
        """Initialized ticks within `words_each_side` bitmap words of `tick`. Two requests."""
        if info.kind is not PoolKind.CONCENTRATED or info.tick_spacing is None:
            raise UnsupportedPool(f"{info.pool} is not a concentrated-liquidity pool")
        spacing = info.tick_spacing
        center = (tick // spacing) // BITMAP_WORD_BITS  # floor == Solidity arithmetic shift
        positions = list(range(center - words_each_side, center + words_each_side + 1))
        res, _ = self.multicall(
            [(info.pool, SEL_TICK_BITMAP + arg_word(w)) for w in positions], block=False
        )
        initialized: list[int] = []
        for wpos, r in zip(positions, res, strict=True):
            if not r.ok or r.value is None:
                raise SourceError(f"tickBitmap({wpos}) failed")
            bits = words(r.value)[0]
            for b in range(BITMAP_WORD_BITS):
                if bits >> b & 1:
                    initialized.append((wpos * BITMAP_WORD_BITS + b) * spacing)
        nets: list[tuple[int, int]] = []
        if initialized:
            res, _ = self.multicall(
                [(info.pool, SEL_TICKS + arg_word(t)) for t in initialized], block=False
            )
            for t, r in zip(initialized, res, strict=True):
                if not r.ok or r.value is None:
                    raise SourceError(f"ticks({t}) failed")
                nets.append((t, signed(words(r.value)[1])))
        return TickData(
            pool=info.pool,
            spacing=spacing,
            covered_lo=positions[0] * BITMAP_WORD_BITS * spacing,
            covered_hi=(positions[-1] + 1) * BITMAP_WORD_BITS * spacing,
            liquidity_net=tuple(sorted(nets)),
        )
