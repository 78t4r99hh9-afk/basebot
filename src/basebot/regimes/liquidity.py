"""On-chain liquidity history: each pool's liquidity depth read directly from Base at
past blocks, once per sample interval (default hourly), cached on disk.

Depth is price-independent, so it moves when liquidity is added or pulled, not when
the price moves:
  v2 pools  sqrt(reserve0 * reserve1)
  v3 pools  balance0 * sqrt(P) + balance1 / sqrt(P): the tokens the pool holds, valued
            and divided by sqrt(price) so a price move alone barely changes it (exactly
            invariant for v2-style liquidity). Active liquidity L was tried first and
            rejected: it jumps whenever the price leaves a busy range (Gate 2 finding).
  v4 pools  active liquidity L (StateView.getLiquidity(poolId)); the singleton
            PoolManager holds all v4 pools' tokens, so per-pool balances do not exist.

Every sample stores the block's own timestamp (Multicall3.getCurrentBlockTimestamp read
in the same call) and is kept only if that real time is close to the wanted time, so no
block-time assumption leaks into the result.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

from basebot.constants import (
    HEX_BASE,
    LIQUIDITY_ANCHOR_BLOCKS,
    LIQUIDITY_REFINE_PASSES,
    MULTICALL3,
    Q96,
    RPC_HISTORY_CHUNK,
    SEL_BALANCE_OF,
    SEL_GET_RESERVES,
    SEL_SLOT0,
    SEL_V4_GET_LIQUIDITY,
    V4_STATE_VIEW,
)
from basebot.data import parse as P
from basebot.data.http import SourceError
from basebot.data.models import PoolInfo, PoolKind
from basebot.data.rpc import (
    BaseRpcClient,
    Call,
    Result,
    arg_word,
    decode_aggregate3,
    encode_aggregate3,
    words,
)
from basebot.regimes.tagger import LiquiditySample

SEL_BLOCK_TIMESTAMP = "0x0f28c97d"  # Multicall3.getCurrentBlockTimestamp()


def _balance_of(token: str, holder: str) -> tuple[str, str]:
    return token, SEL_BALANCE_OF + arg_word(int(holder, HEX_BASE))


def depth_calls(info: PoolInfo) -> list[tuple[str, str]]:
    if info.kind is PoolKind.V2_VOLATILE:
        return [(info.pool, SEL_GET_RESERVES)]
    if info.kind is PoolKind.CONCENTRATED:
        return [
            _balance_of(info.token0, info.pool),
            _balance_of(info.token1, info.pool),
            (info.pool, SEL_SLOT0),
        ]
    if info.kind is PoolKind.V4:
        return [(V4_STATE_VIEW, SEL_V4_GET_LIQUIDITY + info.pool[len("0x") :])]
    raise ValueError(f"unsupported pool kind {info.kind}")


def depth_value(info: PoolInfo, parts: Sequence[Result]) -> float | None:
    """None if any part failed (e.g. the pool did not exist yet at that block)."""
    if not all(r.ok and r.value for r in parts):
        return None
    w = [words(r.value or "") for r in parts]
    if info.kind is PoolKind.V2_VOLATILE:
        return math.sqrt(w[0][0] * w[0][1])
    if info.kind is PoolKind.CONCENTRATED:
        # value of both balances in token1, divided by sqrt(price): price-neutral.
        # For a v2-style curve this equals 2 * sqrt(reserve0 * reserve1) exactly.
        bal0, bal1, sqrt_x96 = (x[0] for x in w)
        s = sqrt_x96 / Q96  # sqrt(price of token0 in token1), raw units
        return bal0 * s + bal1 / s if s > 0 else None
    return float(w[0][0])


class LiquidityHistory:
    def __init__(self, rpc: BaseRpcClient, cache_dir: Path, log: Callable[[str], None] = print):
        self.rpc, self.dir, self.log = rpc, cache_dir, log
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, pool: str) -> Path:
        return self.dir / f"{pool}.json"

    def load(self, pool: str) -> dict[int, tuple[int, float | None]]:
        """grid time -> (block timestamp, depth or None if the pool did not exist)."""
        p = self._path(pool)
        if not p.exists():
            return {}
        return {int(k): (v[0], v[1]) for k, v in json.loads(p.read_text()).items()}

    def samples(self, pool: str) -> list[LiquiditySample]:
        return sorted(
            (LiquiditySample(ts, d) for ts, d in self.load(pool).values() if d is not None),
            key=lambda s: s.ts,
        )

    def _head(self) -> tuple[int, int]:
        """(latest block number, its timestamp)."""
        data = encode_aggregate3([(MULTICALL3, SEL_BLOCK_TIMESTAMP)])
        res = self.rpc.batch([Call("eth_call", MULTICALL3, data), Call("eth_blockNumber")], True)
        if not (res[0].ok and res[1].ok and res[0].value and res[1].value):
            raise SourceError("could not read the latest block")
        ts_res = decode_aggregate3(res[0].value, 1)[0]
        assert ts_res.value is not None
        return P.hex_int(res[1].value.removeprefix("0x")), words(ts_res.value)[0]

    def _timestamps(self, blocks: Sequence[int]) -> dict[int, int]:
        """Real timestamps of the given blocks (blocks the RPC cannot serve are left out)."""
        data = encode_aggregate3([(MULTICALL3, SEL_BLOCK_TIMESTAMP)])
        out: dict[int, int] = {}
        res = self.rpc.batch([Call("eth_call", MULTICALL3, data, b) for b in blocks], True)
        for b, r in zip(blocks, res, strict=True):
            if r.ok and r.value:
                part = decode_aggregate3(r.value, 1)[0]
                if part.ok and part.value:
                    out[b] = words(part.value)[0]
        return out

    @staticmethod
    def _guess(known: list[tuple[int, int]], t: int) -> int:
        """Block expected at time t, interpolated between real (block, timestamp) pairs.
        Base's block time has changed over its life (2 s, later 0.2 s), so no fixed
        block time is assumed anywhere."""
        tss = [ts for _, ts in known]
        j = min(max(bisect.bisect_left(tss, t), 1), len(known) - 1)
        (b0, t0), (b1, t1) = known[j - 1], known[j]
        rate = (b1 - b0) / (t1 - t0) if t1 != t0 else 1.0
        return max(1, round(b0 + (t - t0) * rate))

    def update(
        self, infos: Sequence[PoolInfo], start_ts: int, end_ts: int, step_s: int, tol_s: int
    ) -> None:
        """Fill every grid time in [start_ts, end_ts] that is not cached yet. A sample is
        kept only if its block's real timestamp is within tol_s of the grid time."""
        caches = {i.pool: self.load(i.pool) for i in infos}
        grid = range(start_ts - start_ts % step_s, end_ts + 1, step_s)
        todo = [t for t in grid if any(t not in caches[i.pool] for i in infos)]
        if not todo:
            return
        head_block, head_ts = self._head()
        todo = [t for t in todo if t <= head_ts]
        # Seed the block<->time map with real timestamps every LIQUIDITY_ANCHOR_BLOCKS.
        anchors = list(range(head_block, 0, -LIQUIDITY_ANCHOR_BLOCKS))
        known_map = {head_block: head_ts}
        for k in range(0, len(anchors), RPC_HISTORY_CHUNK):
            got = self._timestamps(anchors[k : k + RPC_HISTORY_CHUNK])
            known_map.update(got)
            if got and min(got.values()) < todo[0]:
                break
        self.log(f"  liquidity: reading {len(todo)} on-chain samples for {len(infos)} pools")
        plan = [depth_calls(i) for i in infos]
        sub = [(MULTICALL3, SEL_BLOCK_TIMESTAMP)] + [c for p in plan for c in p]
        data = encode_aggregate3(sub)
        done = 0
        for attempt in range(1, LIQUIDITY_REFINE_PASSES + 1):
            known = sorted(known_map.items())
            missed: list[int] = []
            for k in range(0, len(todo), RPC_HISTORY_CHUNK):
                batch_t = todo[k : k + RPC_HISTORY_CHUNK]
                blocks = [self._guess(known, t) for t in batch_t]
                calls = [Call("eth_call", MULTICALL3, data, b) for b in blocks]
                try:
                    results = self.rpc.batch(calls, block=True)
                except SourceError as e:
                    self.log(f"  ! liquidity read failed ({e}); kept {done}, retry later")
                    return
                for t, b, r in zip(batch_t, blocks, results, strict=True):
                    parts = decode_aggregate3(r.value, len(sub)) if r.ok and r.value else []
                    if not parts or not parts[0].ok or parts[0].value is None:
                        continue  # block not served: try again next run
                    bts = words(parts[0].value)[0]
                    known_map[b] = bts
                    if abs(bts - t) > tol_s:
                        missed.append(t)  # guess was off: retry with the better map
                        continue
                    at = 1
                    for info, pool_calls in zip(infos, plan, strict=True):
                        depth = depth_value(info, parts[at : at + len(pool_calls)])
                        caches[info.pool][t] = (bts, depth)
                        at += len(pool_calls)
                    done += 1
                for i in infos:
                    self._path(i.pool).write_text(json.dumps(caches[i.pool]))
            self.log(f"  liquidity: pass {attempt}: {done} stored, {len(missed)} to refine")
            todo = missed
            if not todo:
                break
