"""Page 10 Sentiment: spam filter matches a hand count, hard flags veto, one loud account is capped."""

from __future__ import annotations

import asyncio
import random
from datetime import timedelta
from typing import Any

import pytest

from agents.base import Ctx
from agents.sentiment import (
    Announcements,
    CallBudget,
    Post,
    Sentiment,
    SentimentRules,
    SpamBook,
    capped_weights,
    clean,
    product_posts,
    score_coin,
    status_posts,
)
from conftest import T0
from core import db
from core.config import Config

WORDS = ("chart volume breakout support resistance network upgrade wallet fees bridge staking validators "
         "liquidity order book depth spread rally dip whales funding listing roadmap partnership devs launch "
         "mainnet testnet gas airdrop governance vote treasury burn supply demand range trend candle close "
         "weekly monthly target invalidation momentum divergence retest reclaim").split()
OLD = T0 - timedelta(days=800)


def rules(cfg: Config) -> SentimentRules:
    return SentimentRules.from_config(cfg)


def social(i: int, account: str, text: str, *, age_days: int = 800, tone: float = 0.2, eng: int = 200,
           ago_min: int = 0) -> Post:
    ts = T0 - timedelta(minutes=ago_min)
    return Post("x", f"p{i}", "SOL", ts, account, text, tone, account_created=ts - timedelta(days=age_days),
                engagement=eng)


def fixture_100(cfg: Config) -> tuple[list[Post], dict[str, int]]:
    """60 real posts from 30 accounts + 40 spam: 15 young accounts, 15 copies of one shill, 10 cashtag floods."""
    rng = random.Random(7)
    posts = [social(i, f"real{i % 30}", " ".join(rng.sample(WORDS, 12)), ago_min=200 - i) for i in range(60)]
    posts += [social(100 + i, f"new{i}", " ".join(rng.sample(WORDS, 12)), age_days=5, ago_min=150 - i)
              for i in range(15)]
    posts += [social(200 + i, "shill", f"SOL to the moon {'!' * (i % 3 + 1)} buy now before it rips", ago_min=120 - i)
              for i in range(15)]
    posts += [social(300 + i, f"flood{i}", f"$SOL $BONK $WIF $JUP $PYTH $RAY gem alert {i}", ago_min=90 - i)
              for i in range(10)]
    assert len(posts) == cfg.get("sentiment.test_posts")
    hand = {"young account": 15, "near-duplicate": 14, "spam account": 1, "cashtags": 10}   # first shill post is
    return posts, hand                                                                     # kept, then the account


def test_spam_filter_matches_the_hand_count(cfg: Config) -> None:
    posts, hand = fixture_100(cfg)
    spam = SpamBook()
    out = clean(posts, T0, rules(cfg), spam)
    assert out.dropped == cfg.get("sentiment.test_spam_posts") == sum(hand.values())
    assert dict(out.why) == hand
    assert {p.account for p in out.kept} == {f"real{i}" for i in range(30)}
    assert spam.ignored("shill", T0 + timedelta(days=6)) and not spam.ignored("shill", T0 + timedelta(days=8))


def test_withdrawals_paused_headline_vetoes(cfg: Config) -> None:
    r = rules(cfg)
    names, known = {"solana": "SOL"}, {"SOL", "ATOM"}
    item = {"id": "inc1", "name": "Withdrawals Paused - Solana", "status": "investigating",
            "created_at": (T0 - timedelta(hours=3)).isoformat(), "components": [{"name": "Solana"}]}
    posts = status_posts({"incidents": [item]}, names, known, r)
    assert [(p.coin, p.kind, p.official) for p in posts] == [("SOL", "hard", True)]
    v = Sentiment(r).run(Ctx("SOL", T0, {"sentiment": {"posts": posts}}))
    assert v.veto and v.side == "sell" and "Withdrawals Paused - Solana" in v.reasons[0]
    later = Sentiment(r).run(Ctx("SOL", T0 + timedelta(hours=22), {"sentiment": {"posts": posts}}))
    assert not later.veto                                                  # 25 h old: outside the 24 h window
    other = Sentiment(r).run(Ctx("ATOM", T0, {"sentiment": {"posts": []}}))
    assert not other.veto and other.score == pytest.approx(r.base)


def test_one_loud_account_cannot_move_the_score_more_than_20pct(cfg: Config) -> None:
    r = rules(cfg)
    rng = random.Random(3)
    calm = [social(i, f"acc{i}", " ".join(rng.sample(WORDS, 12)), tone=-0.2, ago_min=i) for i in range(10)]
    loud = [social(100 + i, "loud", " ".join(rng.sample(WORDS, 12)), tone=1.0, eng=10**6, ago_min=i)
            for i in range(50)]
    before = Sentiment(r).run(Ctx("SOL", T0, {"sentiment": {"posts": calm}}))
    after = Sentiment(r).run(Ctx("SOL", T0, {"sentiment": {"posts": calm + loud}}))
    kept = clean(calm + loud, T0, r, SpamBook()).kept
    ws = capped_weights(kept, r)
    share = sum(w for p, w in zip(kept, ws, strict=True) if p.account == "loud") / sum(ws)
    assert share <= r.max_share / 100 + 1e-6
    assert after.score > before.score and after.score - before.score <= r.max_share / 100


def test_listing_scores_up_and_old_headlines_fade(cfg: Config) -> None:
    r = rules(cfg)
    prods = [{"product_id": "ABC-USD", "base_currency_id": "ABC", "new": True, "status": "online",
              "new_at": (T0 - timedelta(hours=2)).isoformat()}]
    posts = product_posts(prods, "USD", r)
    fresh = score_coin(clean(posts, T0, r, SpamBook()), T0, None, r)
    old = score_coin(clean(posts, T0 + timedelta(hours=8), r, SpamBook()), T0 + timedelta(hours=8), None, r)
    assert fresh.score == pytest.approx(r.base + r.tone_w * r.tones["listing"])
    assert old.score == pytest.approx(r.base + r.tone_w * r.tones["listing"] / 2)
    assert fresh.top is not None and fresh.top.text == "exchange adds ABC-USD pair"


def test_halted_pair_is_a_hard_flag(cfg: Config) -> None:
    r = rules(cfg)
    prods = [{"product_id": "XYZ-USD", "base_currency_id": "XYZ", "status": "online", "trading_disabled": True},
             {"product_id": "XYZ-EUR", "base_currency_id": "XYZ", "cancel_only": True}]
    posts = product_posts(prods, "USD", r)
    assert len(posts) == 1 and posts[0].kind == "hard" and "trading_disabled" in posts[0].text


def test_unlock_scales_and_pump_talk_votes_no(cfg: Config) -> None:
    r = rules(cfg)
    unlock = Post("x", "u", "SOL", T0 - timedelta(hours=1), "coinbase", "token unlock", 0.0, "unlock", True,
                  scheduled_for=T0 + timedelta(hours=30))
    read = score_coin(clean([unlock], T0, r, SpamBook()), T0, None, r)
    assert read.score == pytest.approx(r.base * r.unlock_mult)
    week = [social(i, f"a{i}", " ".join(random.Random(i).sample(WORDS, 12)), ago_min=60 * (2 + i * 4))
            for i in range(42)]                                              # 42 mentions over 7 days: 0.25 / h
    hour = [social(100 + i, f"b{i}", " ".join(random.Random(100 + i).sample(WORDS, 12)), ago_min=i)
            for i in range(5)]                                              # 5 this hour: 20x
    flat = Sentiment(r).run(Ctx("SOL", T0, {"sentiment": {"posts": week + hour, "flat": True}}))
    moving = Sentiment(r).run(Ctx("SOL", T0, {"sentiment": {"posts": week + hour, "flat": False}}))
    assert flat.score <= cfg.get("chief.agent_over_score") and any("pump talk" in x for x in flat.reasons)
    assert moving.score > flat.score and not any("pump talk" in x for x in moving.reasons)


def test_budget_and_source_down_is_neutral(cfg: Config) -> None:
    b = CallBudget(2)
    assert b.take(T0) and b.take(T0) and not b.take(T0) and b.take(T0 + timedelta(hours=1))

    class Down:
        async def get(self, url: str, timeout: float) -> Any:
            raise ConnectionError(url)

    con = db.connect(":memory:")
    news = Announcements(con, rules(cfg), "USD", http=Down())
    hard = Post("coinbase-status", "i", "SOL", T0 - timedelta(hours=1), "coinbase", "Paused Sends - Solana (SOL)",
                -1.0, "hard", True)
    news.store([hard, hard])
    assert con.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 1          # counted once
    assert asyncio.run(news.poll(T0)) == 0 and news.down(T0) == ["status", "products"]
    assert news.view("SOL", T0, None)["posts"] == []                             # its part neutral, no veto
