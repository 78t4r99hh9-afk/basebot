"""Agent 07 Sentiment (page 10): a small voice, never the loudest. It can nudge the Chief or block a trade.

Sources (owner's answer 2026-12-02: exchange announcements only):
  status    Coinbase status page: incidents and scheduled maintenance, per coin (status.coinbase.com)
  products  Coinbase Advanced Trade products: new pairs (listings), trading halts and delistings
Announcements are typed (listing, maintenance, delayed, hard flag...) and each type has a fixed tone, so no
sentiment model is needed. The social-post pipeline (cleaning, spam, per-account cap, buzz) is here too and
tested, for the day a social source is approved; official announcements skip the social-only parts.
It never buys because a post says "buy" and never shows a private person's name.
"""

from __future__ import annotations

import difflib
import math
import re
import sqlite3
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

import httpx
import structlog

from agents.base import Agent, Ctx, Side, Vote
from core import db
from core.config import Config
from core.indicators import clip01

log = structlog.get_logger(agent="07 Sentiment")
CASHTAG = re.compile(r"\$[A-Za-z][A-Za-z0-9]{1,9}\b")
TICKER_IN_PARENS = re.compile(r"\(([A-Z0-9]{2,10})\)")
TOKEN = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")


@dataclass(frozen=True)
class Post:
    source: str
    post_id: str
    coin: str
    ts: datetime                     # when it was made (not when we read it)
    account: str                     # an id, never shown on screen
    text: str
    tone: float                      # -1..1
    kind: str = "other"
    official: bool = False           # the exchange itself: no age/engagement/spam/cap/buzz treatment
    account_created: datetime | None = None
    engagement: int = 0
    scheduled_for: datetime | None = None


@dataclass(frozen=True)
class SentimentRules:
    min_age: timedelta
    near_dup: float
    max_cashtags: int
    spam_max: float
    spam_days: timedelta
    max_share: float
    base: float
    tone_w: float
    buzz_w: float
    hard_window: timedelta
    unlock_window: timedelta
    unlock_mult: float
    pump_buzz: float
    half_after: timedelta
    max_calls_h: int
    down_after: timedelta
    poll: timedelta
    age_full: float
    engagement_full: float
    flat_price: float
    flat_volume: float
    hard_words: tuple[str, ...]
    unlock_words: tuple[str, ...]
    tones: Mapping[str, float]
    yes_bar: float

    @classmethod
    def from_config(cls, cfg: Config) -> SentimentRules:
        g = cfg.get
        return cls(min_age=timedelta(days=g("sentiment.min_account_age_days")), near_dup=g("sentiment.near_dup_pct"),
                   max_cashtags=g("sentiment.max_cashtags"), spam_max=g("sentiment.spam_score_max"),
                   spam_days=timedelta(days=g("sentiment.spam_ignore_days")),
                   max_share=g("sentiment.max_account_share_pct"), base=g("sentiment.base"),
                   tone_w=g("sentiment.tone_weight"), buzz_w=g("sentiment.buzz_weight"),
                   hard_window=timedelta(hours=g("sentiment.hard_flag_window_h")),
                   unlock_window=timedelta(hours=g("sentiment.unlock_window_h")),
                   unlock_mult=g("sentiment.unlock_mult"),
                   pump_buzz=g("sentiment.pump_talk_buzz"),
                   half_after=timedelta(hours=g("sentiment.headline_half_weight_h")),
                   max_calls_h=g("sentiment.max_api_calls_h"),
                   down_after=timedelta(minutes=g("sentiment.source_down_neutral_min")),
                   poll=timedelta(minutes=g("sentiment.poll_every_min")), age_full=g("sentiment.age_full_days"),
                   engagement_full=g("sentiment.engagement_full"), flat_price=g("sentiment.pump_flat_price_pct"),
                   flat_volume=g("sentiment.pump_flat_volume_mult"),
                   hard_words=tuple(w.lower() for w in g("sentiment.hard_flag_words")),
                   unlock_words=tuple(w.lower() for w in g("sentiment.unlock_words")),
                   tones=g("sentiment.tones"), yes_bar=g("chief.agent_over_score"))


# ---------- cleaning (social posts; official announcements pass straight through) ----------

@dataclass
class SpamBook:
    """Accounts whose spam score went over the limit, and until when they are ignored."""

    until: dict[str, datetime] = field(default_factory=dict)

    def ignored(self, account: str, now: datetime) -> bool:
        return self.until.get(account, now) > now


@dataclass(frozen=True)
class Cleaned:
    kept: list[Post]
    dropped: int
    total: int
    why: Mapping[str, int]

    @property
    def dropped_pct(self) -> float:
        return self.dropped / self.total * 100 if self.total else 0.0


def clean(posts: Sequence[Post], now: datetime, r: SentimentRules, spam: SpamBook) -> Cleaned:
    """Young accounts, near-duplicates, cashtag spam, spammy accounts out. Oldest post of a duplicate set stays."""
    kept: list[Post] = []
    why: dict[str, int] = {}
    per_account: dict[str, list[bool]] = {}
    for p in sorted(posts, key=lambda p: (p.ts, p.post_id)):
        reason = None if p.official else drop_reason(p, kept, now, r, spam)
        if not p.official:
            per_account.setdefault(p.account, []).append(reason in ("near-duplicate", "cashtags"))
        if reason:
            why[reason] = why.get(reason, 0) + 1
        else:
            kept.append(p)
    for acc, flags in per_account.items():
        if sum(flags) / len(flags) > r.spam_max:
            spam.until[acc] = now + r.spam_days
    still = [p for p in kept if p.official or not spam.ignored(p.account, now)]
    if len(still) < len(kept):
        why["spam account"] = why.get("spam account", 0) + len(kept) - len(still)
    return Cleaned(still, len(posts) - len(still), len(posts), why)


def drop_reason(p: Post, kept: Sequence[Post], now: datetime, r: SentimentRules, spam: SpamBook) -> str | None:
    if spam.ignored(p.account, now):
        return "spam account"
    if p.account_created is None or p.ts - p.account_created < r.min_age:
        return "young account"
    if len(set(CASHTAG.findall(p.text.upper()))) > r.max_cashtags:
        return "cashtags"
    low = p.text.lower()
    if any(difflib.SequenceMatcher(None, low, k.text.lower()).ratio() * 100 >= r.near_dup for k in kept
           if not k.official):
        return "near-duplicate"
    return None


# ---------- score ----------

def weight(p: Post, r: SentimentRules) -> float:
    """account_age_norm x engagement_norm; the exchange's own announcements weigh 1."""
    if p.official:
        return 1.0
    age = (p.ts - p.account_created).days if p.account_created else 0
    return clip01(age / r.age_full) * clip01(math.log1p(p.engagement) / math.log1p(r.engagement_full))


def capped_weights(posts: Sequence[Post], r: SentimentRules) -> list[float]:
    """No single social account may carry more than max_share % of the total weight: scale it down."""
    ws = [weight(p, r) for p in posts]
    for _ in range(len({p.account for p in posts})):          # each pass can only shrink; a few passes settle it
        total = sum(ws)
        if total <= 0:
            break
        per: dict[str, float] = {}
        for p, w in zip(posts, ws, strict=True):
            if not p.official:
                per[p.account] = per.get(p.account, 0.0) + w
        cap = r.max_share / 100 * total
        loud = {a: cap / s for a, s in per.items() if s > cap * (1 + 1e-9)}
        if not loud:
            break
        ws = [w if p.official else w * loud.get(p.account, 1.0) for p, w in zip(posts, ws, strict=True)]
    return ws


def tone_avg(posts: Sequence[Post], now: datetime, r: SentimentRules) -> float:
    """Weighted tone, -1..1. Headlines older than half_after count half (they fade, they don't vanish)."""
    ws = capped_weights(posts, r)
    total = sum(ws)
    if total <= 0:
        return 0.0
    return sum(p.tone * w * (1 / 2 if now - p.ts > r.half_after else 1) for p, w in zip(posts, ws, strict=True)
               ) / total


def mention_times(posts: Iterable[Post]) -> list[datetime]:
    """Social mentions only, one per account per hour (one loud account cannot fake buzz)."""
    seen: dict[tuple[str, datetime], datetime] = {}
    for p in posts:
        if not p.official:
            seen.setdefault((p.account, p.ts.replace(minute=0, second=0, microsecond=0)), p.ts)
    return sorted(seen.values())


def flags(posts: Iterable[Post], now: datetime, r: SentimentRules) -> tuple[list[str], float | None]:
    """(flag lines, hours to the next unlock). Hard flags in the last 24 h veto; an unlock in the next 48 h
    scales the score x0.7."""
    out: list[str] = []
    unlock: float | None = None
    for p in posts:
        if p.kind == "hard" and timedelta(0) <= now - p.ts <= r.hard_window:
            out.append(f"{p.text[:60]} ({p.source}, {p.ts:%m-%d %H:%M} UTC)")
        if p.kind == "unlock" and p.scheduled_for and timedelta(0) <= p.scheduled_for - now <= r.unlock_window:
            h = (p.scheduled_for - now).total_seconds() / 3600
            unlock = h if unlock is None else min(unlock, h)
    return out, unlock


@dataclass(frozen=True)
class SentimentRead:
    score: float
    veto: bool
    pump_talk: bool
    mentions_1h: int
    buzz: float | None
    spam_dropped_pct: float
    flags: list[str]
    top: Post | None
    reasons: list[str]
    unlock_in_h: float | None = None


def score_coin(cleaned: Cleaned, now: datetime, flat: bool | None, r: SentimentRules) -> SentimentRead:
    """score = base + tone_w * weighted tone + buzz_w * clip(buzz - 1), then the unlock factor, then 0..1."""
    posts = [p for p in cleaned.kept if p.ts <= now]
    tone = tone_avg(posts, now, r)
    mentions = mention_times(posts)
    m1 = sum(1 for t in mentions if timedelta(0) <= now - t < timedelta(hours=1))
    m7 = sum(1 for t in mentions if timedelta(0) <= now - t < timedelta(days=7)) / (7 * 24)
    buzz = m1 / m7 if m7 > 0 else None
    score = r.base + r.tone_w * tone + r.buzz_w * clip01((buzz or 0.0) - 1)
    hard, unlock = flags(posts, now, r)
    if unlock is not None:
        score *= r.unlock_mult
    score = clip01(score)
    pump = buzz is not None and buzz > r.pump_buzz and bool(flat)
    top = max(posts, key=lambda p: (abs(p.tone) * (1 if now - p.ts <= r.half_after else 1 / 2), p.ts), default=None)
    reasons = [f"mentions {m1}" + (f" (x{buzz:.1f})" if buzz is not None else "") +
               f", {cleaned.dropped_pct:.0f}% spam out, {('flags: ' + '; '.join(hard)) if hard else 'no flags'}"]
    if unlock is not None:
        reasons.append(f"unlock or big release within {r.unlock_window.total_seconds() / 3600:.0f}h: x{r.unlock_mult}")
    if pump:
        reasons.append("pump talk: loud and empty (price and volume flat)")
    return SentimentRead(round(score, 4), bool(hard), pump, m1, buzz, cleaned.dropped_pct, hard, top, reasons,
                         None if unlock is None else round(unlock, 1))


@dataclass
class Sentiment(Agent):
    """Reads ctx.data["sentiment"] = {"posts": [...], "flat": bool|None, "down": [...]}."""

    rules: SentimentRules
    spam: SpamBook = field(default_factory=SpamBook)
    name: str = "07 Sentiment"

    def run(self, ctx: Ctx) -> Vote:
        view = ctx.data.get("sentiment") or {}
        r = self.rules
        read = score_coin(clean(view.get("posts", ()), ctx.now, r, self.spam), ctx.now, view.get("flat"), r)
        reasons = list(read.reasons)
        if view.get("down"):
            reasons.append(f"source down: {', '.join(view['down'])} (its part neutral)")
        score = min(read.score, r.yes_bar) if read.pump_talk else read.score
        top = read.top
        levels = {"score": score, "mentions_1h": read.mentions_1h, "buzz": read.buzz,
                  "spam_dropped_pct": round(read.spam_dropped_pct, 1), "flags": read.flags or "none",
                  "unlock_in_h": read.unlock_in_h,
                  "top_headline": {"text": top.text, "source": top.source, "ts": top.ts.isoformat()} if top else None}
        side: Side = "sell" if read.veto else ("buy" if score > r.base else "none")
        return Vote(self.name, ctx.coin, side, score, read.veto, tuple(reasons), 0.0, levels=levels)


# ---------- announcement sources ----------

def classify(text: str, r: SentimentRules) -> str:
    low = text.lower()
    if any(w in low for w in r.hard_words) or re.search(r"\bpaused\b", low):
        return "hard"
    if any(w in low for w in r.unlock_words):
        return "unlock"
    if "delayed" in low or "degraded" in low:
        return "delayed"
    if "maintenance" in low or "upgrade" in low or "migration" in low:
        return "maintenance"
    if "listing" in low or "adds" in low or "new pair" in low:
        return "listing"
    return "other"


def coins_in(text: str, components: Sequence[str], names: Mapping[str, str], known: set[str]) -> set[str]:
    """Tickers in parentheses, bare tickers we list, and status-page components named after a currency."""
    found = set(TICKER_IN_PARENS.findall(text)) | {t for t in TOKEN.findall(text) if t in known}
    found |= {names[c.lower()] for c in components if c.lower() in names}
    return {c for c in found if c in known}


def status_posts(payload: Mapping[str, Any], names: Mapping[str, str], known: set[str], r: SentimentRules
                 ) -> list[Post]:
    """Statuspage JSON (incidents and scheduled_maintenances) -> one Post per coin per item."""
    out = []
    for key in ("incidents", "scheduled_maintenances"):
        for item in payload.get(key, ()):
            comps = [c.get("name", "") for c in item.get("components", ())]
            text = str(item.get("name", ""))
            kind = classify(text, r)
            tone = r.tones["resolved"] if kind != "hard" and item.get("status") in ("resolved", "completed") \
                else r.tones[kind]
            ts = datetime.fromisoformat(item["created_at"])
            sched = item.get("scheduled_for")
            for coin in sorted(coins_in(text, comps, names, known)):
                out.append(Post("coinbase-status", str(item["id"]), coin, ts, "coinbase", text, tone, kind,
                                True, scheduled_for=datetime.fromisoformat(sched) if sched else None))
    return out


def product_posts(products: Sequence[Mapping[str, Any]], quote: str, r: SentimentRules) -> list[Post]:
    """Listings (new_at) and halts/delistings from the product list. The post time is the listing time, or the
    time we first saw the halt (the API gives no time for those)."""
    out = []
    for p in products:
        pid, base = str(p.get("product_id", "")), str(p.get("base_currency_id", ""))
        if not pid.endswith(f"-{quote}"):
            continue
        new_at = p.get("new_at")
        if p.get("new") and new_at:
            listed = datetime.fromisoformat(new_at.replace("Z", "+00:00"))
            out.append(Post("coinbase-products", f"list-{pid}", base, listed, "coinbase",
                            f"exchange adds {pid} pair", r.tones["listing"], "listing", True))
        halted = [k for k in ("trading_disabled", "cancel_only", "is_disabled") if p.get(k)] + (
            [f"status {p.get('status')}"] if p.get("status") not in (None, "online") else [])
        if halted:
            out.append(Post("coinbase-products", f"halt-{pid}-{'-'.join(halted)}", base, datetime.min,
                            "coinbase", f"{pid} trading halted ({', '.join(halted)})", r.tones["hard"], "hard", True))
    return out


@dataclass
class CallBudget:
    """Max N API calls per rolling hour across all sources."""

    limit: int
    calls: deque[datetime] = field(default_factory=deque)

    def take(self, now: datetime) -> bool:
        while self.calls and now - self.calls[0] >= timedelta(hours=1):
            self.calls.popleft()
        if len(self.calls) >= self.limit:
            return False
        self.calls.append(now)
        return True


@dataclass
class Announcements:
    """Polls the sources, stores each post once (at the time it was made), serves per-coin views."""

    con: sqlite3.Connection
    rules: SentimentRules
    quote: str
    http: Any = None
    budget: CallBudget | None = None
    last_ok: dict[str, datetime] = field(default_factory=dict)
    down_logged: set[str] = field(default_factory=set)
    first_seen: dict[str, datetime] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    known: set[str] = field(default_factory=set)
    platform: str = "none"                           # status page indicator: none / minor / major / critical
    halted: dict[str, str] = field(default_factory=dict)

    STATUS = "https://status.coinbase.com/api/v2/{}.json"
    CURRENCIES = "https://api.exchange.coinbase.com/currencies"
    PRODUCTS = "https://api.coinbase.com/api/v3/brokerage/market/products"

    async def get(self, url: str, now: datetime) -> Any:
        assert self.budget is not None and self.http is not None
        if not self.budget.take(now):
            raise RuntimeError("sentiment API budget used up for this hour")
        resp = await self.http.get(url, timeout=20)
        resp.raise_for_status()
        return resp.json()

    async def poll(self, now: datetime) -> int:
        """One pass over every source. A failing source is skipped; the others still count."""
        self.budget = self.budget or CallBudget(self.rules.max_calls_h)
        new = 0
        for name, job in (("currencies", self.poll_currencies), ("status", self.poll_status),
                          ("products", self.poll_products)):
            try:
                new += await job(now)
                self.last_ok[name] = now
                self.down_logged.discard(name)
            except Exception as err:  # noqa: BLE001 - one source down never stops the others
                self.check_down(name, now, err)
        return new

    async def poll_currencies(self, now: datetime) -> int:
        cur = await self.get(self.CURRENCIES, now)
        crypto = [c for c in cur if (c.get("details") or {}).get("type") == "crypto"]
        self.known = {str(c["id"]) for c in crypto}
        self.names = {str(c["name"]).lower(): str(c["id"]) for c in crypto if c.get("name")}
        return 0

    async def poll_status(self, now: datetime) -> int:
        summary = await self.get(self.STATUS.format("status"), now)
        self.platform = str((summary.get("status") or {}).get("indicator", "none"))
        n = 0
        for part in ("incidents", "scheduled-maintenances"):
            n += self.store(status_posts(await self.get(self.STATUS.format(part), now), self.names, self.known,
                                         self.rules))
        return n

    async def poll_products(self, now: datetime) -> int:
        payload = await self.get(self.PRODUCTS, now)
        self.halted = {p.coin: p.text for p in product_posts(payload.get("products", ()), self.quote, self.rules)
                       if p.kind == "hard"}
        posts = [replace(p, ts=self.first_seen.setdefault(p.post_id, now)) if p.ts == datetime.min else p
                 for p in product_posts(payload.get("products", ()), self.quote, self.rules)]   # halts: first seen
        return self.store(posts)

    def exchange_status(self, coin: str) -> str | None:
        """For 09 Risk: None = normal. A halted pair or a major/critical platform incident is not normal."""
        if coin in self.halted:
            return self.halted[coin]
        if self.platform in ("major", "critical"):
            return f"Coinbase status: {self.platform} incident"
        return None

    def check_down(self, name: str, now: datetime, err: Exception) -> None:
        last = self.last_ok.get(name)
        if (last is None or now - last >= self.rules.down_after) and name not in self.down_logged:
            self.down_logged.add(name)
            log.warning("sentiment source down: its part is neutral", source=name, error=f"{type(err).__name__}")

    def down(self, now: datetime) -> list[str]:
        return [s for s in ("status", "products") if s in self.down_logged or (
            s in self.last_ok and now - self.last_ok[s] >= self.rules.down_after)]

    def store(self, posts: Sequence[Post]) -> int:
        cur = self.con.executemany(
            "INSERT OR IGNORE INTO posts (source, post_id, coin, ts, account, text, tone, kind, official, scheduled) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(p.source, p.post_id, p.coin, db.iso(p.ts), p.account, p.text, p.tone, p.kind, int(p.official),
              db.iso(p.scheduled_for) if p.scheduled_for else None) for p in posts])
        return max(cur.rowcount, 0)

    def view(self, coin: str, now: datetime, flat: bool | None) -> dict[str, Any]:
        """Last 8 days of this coin's posts (7-day buzz + 24 h flags), without sources that are down."""
        down = self.down(now)
        sources = {"status": "coinbase-status", "products": "coinbase-products"}
        skip = {sources[d] for d in down}
        rows = self.con.execute("SELECT source, post_id, coin, ts, account, text, tone, kind, official, scheduled "
                                "FROM posts WHERE coin=? AND ts>=? AND ts<=? ORDER BY ts",
                                (coin, db.iso(now - timedelta(days=8)), db.iso(now))).fetchall()
        posts = [Post(s, i, c, datetime.fromisoformat(t), a, x, tone, k, bool(o),
                      scheduled_for=datetime.fromisoformat(sc) if sc else None)
                 for s, i, c, t, a, x, tone, k, o, sc in rows if s not in skip]
        return {"posts": posts, "flat": flat, "down": down}


def price_flat(bars: Mapping[str, Sequence[Any]] | None, now: datetime, r: SentimentRules) -> bool | None:
    """Price and volume flat over the last hour (for "pump talk"). None = not enough candles."""
    h = [b for b in (bars or {}).get("1h", ()) if b.ts + timedelta(hours=1) <= now]
    if len(h) < 7 * 24 + 1:
        return None
    last, avg = h[-1], sum(b.v for b in h[-7 * 24 - 1:-1]) / (7 * 24)
    move = abs(last.c / last.o - 1) * 100 if last.o else 0.0
    return move < r.flat_price and (avg <= 0 or last.v < r.flat_volume * avg)


def http_client() -> httpx.AsyncClient:
    """Public endpoints only, no keys. Generic user agent (no personal details)."""
    return httpx.AsyncClient(headers={"User-Agent": "nightbot"}, follow_redirects=False)

