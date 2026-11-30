"""Read-only API clients: GeckoTerminal (discovery), DexScreener (pool state),
GoPlus and Honeypot.is (token safety). Each parses into typed models and raises
SourceError on anything it cannot fully trust.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from basebot.config import DexScreenerConfig, SafetyFlag, SourceConfig
from basebot.constants import (
    BASE_CHAIN_ID_STR,
    BURN_ADDRESSES,
    DEXSCREENER_CHAIN,
    ERROR_SNIPPET_CHARS,
    GECKO_MINUTE_AGGREGATES,
    GECKO_NETWORK,
    GECKO_OHLCV_PAGE,
    GOPLUS_FRACTION_TO_PERCENT,
    TOP_HOLDER_COUNT,
)
from basebot.data import parse as P
from basebot.data.http import RateLimiter, Retrier, SourceError, Transport
from basebot.data.models import DexPair, PoolRef, TxnCounts, Window


def _url(cfg: SourceConfig, path: str) -> str:
    return str(cfg.base_url).rstrip("/") + path


@dataclass(frozen=True)
class Skipped:
    ident: str
    reason: str


@dataclass
class Discovery:
    pools: list[PoolRef] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)


# ---- GeckoTerminal -----------------------------------------------------------------


class _RestClient:
    """Blocking client for non-hot-path sources: waits on the limiter and retries."""

    def __init__(
        self, cfg: SourceConfig, transport: Transport, limiter: RateLimiter, retry: Retrier
    ) -> None:
        self.cfg, self.t, self.limiter, self.retry = cfg, transport, limiter, retry

    def _get(self, url: str, params: dict[str, str]) -> Any:
        def once() -> Any:
            self.limiter.acquire(block=True)
            return self.t.get_json(url, params)

        return self.retry(once)


class GeckoTerminalClient(_RestClient):
    FEEDS = ("trending_pools", "new_pools")
    TOP_POOLS = "pools"  # top pools by 24h volume (research universe)

    def feed(self, feed: str, page: int) -> Discovery:
        if feed not in (*self.FEEDS, self.TOP_POOLS):
            raise ValueError(f"unknown feed {feed}")
        raw = self._get(_url(self.cfg, f"/networks/{GECKO_NETWORK}/{feed}"), {"page": str(page)})
        return parse_gecko_pools(raw, feed)

    def ohlcv(
        self, pool: str, token: str, timeframe_minutes: int, before_ts: int | None
    ) -> list[tuple[int, float, float, float, float, float]]:
        """USD OHLCV bars for `token` in `pool`, newest first, one API page."""
        if timeframe_minutes not in GECKO_MINUTE_AGGREGATES:
            raise ValueError(f"unsupported timeframe {timeframe_minutes}m")
        params = {
            "aggregate": str(timeframe_minutes),
            "limit": str(GECKO_OHLCV_PAGE),
            "currency": "usd",
            "token": token,
        }
        if before_ts is not None:
            params["before_timestamp"] = str(before_ts)
        raw = self._get(
            _url(self.cfg, f"/networks/{GECKO_NETWORK}/pools/{pool}/ohlcv/minute"), params
        )
        return parse_gecko_ohlcv(raw)


def parse_gecko_ohlcv(raw: Any) -> list[tuple[int, float, float, float, float, float]]:
    try:
        rows = P.arr(P.obj(P.obj(raw, "ohlcv")["data"], "data")["attributes"]["ohlcv_list"], "list")
        out = []
        for r in rows:
            ts, o, h, lo, c, v = P.arr(r, "bar")  # ValueError on wrong length
            out.append((P.integer(ts), P.num(o), P.num(h), P.num(lo), P.num(c), P.num(v)))
    except (KeyError, TypeError, ValueError) as e:
        raise SourceError(f"geckoterminal ohlcv schema: {e}") from e
    return out


def _gecko_id(v: Any) -> str:
    """'base_0xabc...' -> '0xabc...' (raises for other networks)."""
    s = P.obj(v, "relationship")["data"]["id"]
    prefix = f"{GECKO_NETWORK}_"
    if not isinstance(s, str) or not s.startswith(prefix):
        raise P.ParseError(f"not a {GECKO_NETWORK} id: {s!r}")
    return s[len(prefix) :]


def parse_gecko_pools(raw: Any, feed: str) -> Discovery:
    out = Discovery()
    for item in P.arr(P.obj(raw, "gecko")["data"], "gecko.data"):
        ident = str(item.get("id", "?")) if isinstance(item, dict) else "?"
        try:
            a = P.obj(item["attributes"], "attributes")
            rel = P.obj(item["relationships"], "relationships")
            addr = a["address"]
            if not P.is_address(addr):
                out.skipped.append(Skipped(ident, "pool id is not a contract address (v4?)"))
                continue
            out.pools.append(
                PoolRef(
                    pool=P.address(addr),
                    dex_id=str(rel["dex"]["data"]["id"]),
                    name=str(a.get("name", "")),
                    base_token=P.address(_gecko_id(rel["base_token"])),
                    quote_token=P.address(_gecko_id(rel["quote_token"])),
                    reserve_usd=P.num(a["reserve_in_usd"]),
                    created_at=P.iso_datetime(a["pool_created_at"]),
                    feed=feed,
                )
            )
        except (KeyError, TypeError, P.ParseError, ValidationError) as e:
            out.skipped.append(Skipped(ident, f"unparseable: {e}"[:ERROR_SNIPPET_CHARS]))
    return out


# ---- DexScreener -------------------------------------------------------------------


class DexScreenerClient:
    def __init__(self, cfg: DexScreenerConfig, transport: Transport, limiter: RateLimiter) -> None:
        self.cfg, self.t, self.limiter = cfg, transport, limiter

    def pairs(self, pools: Sequence[str]) -> dict[str, DexPair]:
        """Hot path: never waits on the rate limiter; raises RateLimited instead."""
        out: dict[str, DexPair] = {}
        step = self.cfg.max_pairs_per_request
        for i in range(0, len(pools), step):
            chunk = ",".join(pools[i : i + step])
            self.limiter.acquire(block=False)
            raw = self.t.get_json(_url(self.cfg, f"/latest/dex/pairs/{DEXSCREENER_CHAIN}/{chunk}"))
            out.update(parse_dex_pairs(raw))
        return out


def _windows(d: Any, conv: Any) -> dict[Window, Any]:
    if d is None:
        return {}
    src = P.obj(d, "windows")
    return {w: conv(src[w.value]) for w in Window if src.get(w.value) is not None}


def parse_dex_pairs(raw: Any) -> dict[str, DexPair]:
    """Pairs on other chains or with unusable fields are dropped, not guessed."""
    out: dict[str, DexPair] = {}
    for p in P.arr(P.obj(raw, "dexscreener").get("pairs") or [], "pairs"):
        try:
            if p.get("chainId") != DEXSCREENER_CHAIN:
                continue
            pool = P.address(p["pairAddress"])
            created = p.get("pairCreatedAt")
            pair = DexPair(
                pool=pool,
                dex_id=str(p["dexId"]),
                base_token=P.address(p["baseToken"]["address"]),
                base_symbol=str(p["baseToken"].get("symbol", "")),
                quote_token=P.address(p["quoteToken"]["address"]),
                quote_symbol=str(p["quoteToken"].get("symbol", "")),
                price_usd=P.num(p["priceUsd"]),
                price_native=P.num(p["priceNative"]),
                liquidity_usd=P.num(P.obj(p["liquidity"], "liquidity")["usd"]),
                fdv_usd=P.opt_num(p.get("fdv")),
                market_cap_usd=P.opt_num(p.get("marketCap")),
                created_at=P.epoch_ms(created) if created is not None else None,
                volume_usd=_windows(p.get("volume"), P.num),
                txns=_windows(
                    p.get("txns"),
                    lambda t: TxnCounts(buys=P.integer(t["buys"]), sells=P.integer(t["sells"])),
                ),
                price_change_pct=_windows(p.get("priceChange"), P.num),
            )
        except (KeyError, TypeError, AttributeError, P.ParseError, ValidationError):
            continue
        out[pool] = pair
    return out


# ---- token safety: GoPlus + Honeypot.is ------------------------------------------------


@dataclass
class SafetyPart:
    """One source's view. Merged into a SafetyReport by the safety service."""

    source: str
    flags: set[SafetyFlag] = field(default_factory=set)
    unknown: set[SafetyFlag] = field(default_factory=set)
    buy_tax_pct: float | None = None
    sell_tax_pct: float | None = None
    top10_holder_pct: float | None = None
    top10_contract_pct: float | None = None
    owner_pct: float | None = None
    creator_pct: float | None = None
    holder_count: int | None = None

    def mark(self, flag: SafetyFlag, value: bool | None) -> None:
        if value is None:
            self.unknown.add(flag)
        elif value:
            self.flags.add(flag)


_GOPLUS_FLAGS: dict[str, tuple[SafetyFlag, bool]] = {
    # field -> (flag, flag is raised when field == this value)
    "is_honeypot": (SafetyFlag.HONEYPOT, True),
    "cannot_buy": (SafetyFlag.CANNOT_BUY, True),
    "cannot_sell_all": (SafetyFlag.CANNOT_SELL_ALL, True),
    "is_open_source": (SafetyFlag.NOT_OPEN_SOURCE, False),
    "is_proxy": (SafetyFlag.PROXY, True),
    "is_mintable": (SafetyFlag.MINTABLE, True),
    "hidden_owner": (SafetyFlag.HIDDEN_OWNER, True),
    "owner_change_balance": (SafetyFlag.OWNER_CHANGE_BALANCE, True),
    "can_take_back_ownership": (SafetyFlag.CAN_TAKE_BACK_OWNERSHIP, True),
    "selfdestruct": (SafetyFlag.SELFDESTRUCT, True),
    "external_call": (SafetyFlag.EXTERNAL_CALL, True),
    "transfer_pausable": (SafetyFlag.TRANSFER_PAUSABLE, True),
    "is_blacklisted": (SafetyFlag.BLACKLIST, True),
    "slippage_modifiable": (SafetyFlag.SLIPPAGE_MODIFIABLE, True),
    "personal_slippage_modifiable": (SafetyFlag.PERSONAL_SLIPPAGE_MODIFIABLE, True),
    "trading_cooldown": (SafetyFlag.TRADING_COOLDOWN, True),
    "anti_whale_modifiable": (SafetyFlag.ANTI_WHALE_MODIFIABLE, True),
    "honeypot_with_same_creator": (SafetyFlag.HONEYPOT_SAME_CREATOR, True),
}


class GoPlusClient(_RestClient):
    def token_security(self, token: str) -> SafetyPart:
        raw = self._get(
            _url(self.cfg, f"/token_security/{BASE_CHAIN_ID_STR}"),
            {"contract_addresses": token},
        )
        return parse_goplus(raw, token)


def _pct_of_supply(v: Any) -> float:
    return P.num(v) * GOPLUS_FRACTION_TO_PERCENT  # GoPlus percents are fractions of 1


def parse_goplus(raw: Any, token: str) -> SafetyPart:
    r = P.obj(raw, "goplus")
    if r.get("code") != 1:
        raise SourceError(f"goplus error: {r.get('message')!r}")
    result = P.obj(r.get("result"), "goplus.result")
    t = result.get(token.lower())
    if t is None:
        raise SourceError("goplus has no data for this token")
    t = P.obj(t, "goplus.token")
    part = SafetyPart(source="goplus")
    try:
        for fld, (flag, bad_when) in _GOPLUS_FLAGS.items():
            v = P.flag01(t.get(fld))
            part.mark(flag, None if v is None else v == bad_when)
        part.buy_tax_pct = _opt_pct(t.get("buy_tax"))
        part.sell_tax_pct = _opt_pct(t.get("sell_tax"))
        part.owner_pct = _opt_pct(t.get("owner_percent"))
        part.creator_pct = _opt_pct(t.get("creator_percent"))
        hc = t.get("holder_count")
        part.holder_count = P.integer(hc) if hc not in (None, "") else None
        part.top10_holder_pct, part.top10_contract_pct = _top10(t)
    except (KeyError, TypeError, P.ParseError) as e:
        raise SourceError(f"goplus schema: {e}") from e
    return part


def _opt_pct(v: Any) -> float | None:
    return None if v in (None, "") else _pct_of_supply(v)


def _pool_addresses(t: dict[str, Any]) -> set[str]:
    pools: set[str] = set()
    for d in t.get("dex") or []:
        pair = d.get("pair") if isinstance(d, dict) else None
        if P.is_address(pair):
            pools.add(P.address(pair))
    return pools


def _top10(t: dict[str, Any]) -> tuple[float | None, float | None]:
    """(wallet share, contract share) of supply held by the top holders, excluding
    burn addresses, locked holdings and the token's own liquidity pools.
    Contracts (staking, vesting, treasury...) are reported separately; a holder whose
    contract status is unknown counts as a wallet (conservative)."""
    holders = t.get("holders")
    if not holders:
        return None, None
    pools = _pool_addresses(t)
    wallets: list[float] = []
    contracts: list[float] = []
    for h in P.arr(holders, "holders"):
        addr = P.address(h["address"])
        if addr in BURN_ADDRESSES or addr in pools or P.flag01(h.get("is_locked")):
            continue
        share = _pct_of_supply(h["percent"])
        (contracts if P.flag01(h.get("is_contract")) else wallets).append(share)
    top = TOP_HOLDER_COUNT
    return sum(sorted(wallets, reverse=True)[:top]), sum(sorted(contracts, reverse=True)[:top])


class HoneypotClient(_RestClient):
    def check(self, token: str) -> SafetyPart:
        raw = self._get(
            _url(self.cfg, "/IsHoneypot"), {"address": token, "chainID": BASE_CHAIN_ID_STR}
        )
        return parse_honeypot(raw)


def parse_honeypot(raw: Any) -> SafetyPart:
    r = P.obj(raw, "honeypot")
    part = SafetyPart(source="honeypot.is")
    try:
        if str(P.obj(r.get("chain") or {}, "chain").get("id")) != BASE_CHAIN_ID_STR:
            raise SourceError("honeypot.is answered for a different chain")
        sim_ok = r.get("simulationSuccess")
        if sim_ok is not True:
            part.flags.add(SafetyFlag.SIMULATION_FAILED)
        hp = (r.get("honeypotResult") or {}).get("isHoneypot")
        part.mark(SafetyFlag.HONEYPOT, hp if isinstance(hp, bool) else None)
        sim = r.get("simulationResult") or {}
        part.buy_tax_pct = P.opt_num(sim.get("buyTax"))  # honeypot.is reports percent
        part.sell_tax_pct = P.opt_num(sim.get("sellTax"))
        code = r.get("contractCode") or {}
        if isinstance(code.get("openSource"), bool):
            part.mark(SafetyFlag.NOT_OPEN_SOURCE, not code["openSource"])
        if isinstance(code.get("isProxy"), bool):
            part.mark(SafetyFlag.PROXY, code["isProxy"])
    except (KeyError, TypeError, AttributeError, P.ParseError) as e:
        raise SourceError(f"honeypot.is schema: {e}") from e
    return part
