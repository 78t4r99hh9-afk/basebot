"""Agent 10 Chief (page 13). It doesn't analyze anything. It collects the votes, weighs them by each agent's
real track record, checks every veto and makes one decision. Then it explains it in one line.

  01 Scanner -> 02 Regime -> [03..07 in parallel] -> 08 Debate -> 09 Risk -> 10 Chief
Regime or Risk veto: no trade, no exceptions. Any other veto: no trade, unless override is on (off by default)
and 2 other agents score over chief.override_score. wscore = sum(w * score) / sum(w) over agents 03-08.
BUY only if wscore >= chief.min_wscore and 5 of the 6 agents scored over the yes bar. Missing vote = no.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from agents.base import Vote
from core.config import Config
from core.loop import Decision, RegimeReading

log = structlog.get_logger(agent="10 Chief")
VOTERS = ("03", "04", "05", "06", "07", "08")          # the six weighted agents
NEEDED = (*VOTERS, "09")                                # 09 Risk sizes and vetoes, it doesn't score
SENTIMENT = "07"


@dataclass(frozen=True)
class ChiefRules:
    min_wscore: float
    min_over: int
    over: float
    override_on: bool
    override_n: int
    override_score: float
    w_start: float
    w_days: int
    w_step: float
    w_min: float
    w_max: float
    exit_p: float
    exit_one_pct: float
    cooldown: timedelta
    full: float
    reduced_mult: float
    watch: float
    watch_recheck: timedelta
    sent_share: float

    @classmethod
    def from_config(cls, cfg: Config) -> ChiefRules:
        g = cfg.get
        return cls(min_wscore=g("chief.min_wscore"), min_over=g("chief.min_agents_over"),
                   over=g("chief.agent_over_score"), override_on=g("chief.override_enabled"),
                   override_n=g("chief.override_agents"), override_score=g("chief.override_score"),
                   w_start=g("chief.weight_start"), w_days=g("chief.weight_days"), w_step=g("chief.weight_step_max"),
                   w_min=g("chief.weight_min"), w_max=g("chief.weight_max"), exit_p=g("chief.exit_p_win"),
                   exit_one_pct=g("chief.exit_one_signal_close_pct"),
                   cooldown=timedelta(minutes=g("chief.skip_cooldown_min")), full=g("chief.band_full"),
                   reduced_mult=g("chief.band_reduced_mult"), watch=g("chief.band_watch"),
                   watch_recheck=timedelta(minutes=g("chief.watch_recheck_min")),
                   sent_share=g("sentiment.max_chief_share_pct"))


# ---------- weights ----------

def effective(weights: Mapping[str, float], r: ChiefRules) -> dict[str, float]:
    """Sentiment is a small voice: its weight is clamped to max 10% of the total (page 10)."""
    w = {a: weights.get(a, r.w_start) for a in VOTERS}
    others = sum(v for a, v in w.items() if a != SENTIMENT)
    cap = r.sent_share / 100 * others / (1 - r.sent_share / 100)
    w[SENTIMENT] = min(w[SENTIMENT], cap)
    return w


def weekly_weights(current: Mapping[str, float], precision: Mapping[str, float | None], r: ChiefRules
                   ) -> dict[str, float]:
    """Sunday: move each weight toward its agent's last-60-day precision (as a weight: precision x 2, so 50%
    right = 1.0). Max +-0.15 a week, kept in 0.5-1.5. A suggestion only: live after the owner types "ok weights"."""
    out = {}
    for a in VOTERS:
        w = current.get(a, r.w_start)
        p = precision.get(a)
        target = w if p is None else min(max(p * 2 * r.w_start, r.w_min), r.w_max)
        step = max(-r.w_step, min(r.w_step, target - w))
        out[a] = round(min(max(w + step, r.w_min), r.w_max), 4)
    return out


@dataclass
class Weights:
    """data/weights.json: {"live": {...}, "suggested": {...}}. The Chief never changes a weight on its own."""

    path: Path
    r: ChiefRules

    def read(self) -> dict[str, Any]:
        try:
            return dict(json.loads(self.path.read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def live(self) -> dict[str, float]:
        return {a: float(self.read().get("live", {}).get(a, self.r.w_start)) for a in VOTERS}

    def suggest(self, precision: Mapping[str, float | None]) -> dict[str, float]:
        new = weekly_weights(self.live(), precision, self.r)
        self.write({**self.read(), "suggested": new})
        return new

    def ok_weights(self) -> bool:
        """The owner typed "ok weights": the suggestion goes live."""
        st = self.read()
        if not st.get("suggested"):
            return False
        self.write({"live": st["suggested"]})
        return True

    def write(self, st: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, sort_keys=True))
        tmp.replace(self.path)


# ---------- the decision ----------

def short(v: Vote) -> str:
    """One agent's part of the why: its first reason, trimmed."""
    return f"{v.agent[3:]}: {v.reasons[0][:48]}" if v.reasons else v.agent


def summary(by: Mapping[str, Vote]) -> str:
    """'A-break, whales 214k:38k, p .66' style: the facts the votes quote, as few words as possible."""
    parts = []
    c = by.get("04")
    if c and c.levels.get("grade"):
        parts.append(f"{c.levels['grade']}-break")
    w = by.get("03")
    if w and w.levels.get("buy_usd"):
        buy, sell = w.levels["buy_usd"], w.levels.get("sell_usd") or 0
        parts.append(f"whales {buy / sell:.1f}:1" if sell else f"whales ${buy / 1e3:.0f}k:0")
    f = by.get("06")
    if f and f.levels.get("p_win") is not None:
        parts.append(f"p {f.levels['p_win']:.2f}".replace("0.", "."))
    return ", ".join(parts) or "no setup facts"


@dataclass
class Chief:
    rules: ChiefRules
    weights: Weights
    skipped: dict[str, datetime] = field(default_factory=dict)
    watching: dict[str, datetime] = field(default_factory=dict)
    locks: dict[str, threading.Lock] = field(default_factory=dict)
    name: str = "10 Chief"

    def decide(self, coin: str, votes: Sequence[Vote], regime: RegimeReading, now: datetime) -> Decision:
        lock = self.locks.setdefault(coin, threading.Lock())
        if not lock.acquire(blocking=False):                   # one coin, one brain
            return Decision(coin, "SKIP", 0.0, 0.0, "busy: another decision on this coin is running", tuple(votes))
        try:
            d = self.judge(coin, votes, regime, now)
        finally:
            lock.release()
        if d.action == "SKIP":
            self.watching.pop(coin, None)
            if had_setup(votes) and not self.cooling(coin, now):    # the 15 min start at the skip of a setup
                self.skipped[coin] = now
        elif d.action == "WATCH":
            self.watching.setdefault(coin, now)
        else:
            self.watching.pop(coin, None)
        log.info(chat_line(d))
        return d

    def cooling(self, coin: str, now: datetime) -> bool:
        t = self.skipped.get(coin)
        return t is not None and now - t < self.rules.cooldown

    def judge(self, coin: str, votes: Sequence[Vote], regime: RegimeReading, now: datetime) -> Decision:
        r, vs = self.rules, tuple(votes)
        by = {v.agent[:2]: v for v in votes}
        if regime.state == "RISK-OFF":
            return skip(coin, f"Regime veto: RISK-OFF ({regime.reasons[0] if regime.reasons else ''})", vs)
        missing = [a for a in NEEDED if a not in by]
        if missing:
            return skip(coin, f"missing vote: {', '.join(missing)} (missing = no)", vs)
        risk = by["09"]
        if risk.veto:
            return skip(coin, f"Risk veto: {'; '.join(risk.reasons[1:2]) or risk.reasons[0]}", vs)
        w = effective(self.weights.live(), r)
        ws = round(sum(w[a] * by[a].score for a in VOTERS) / sum(w.values()), 4)
        over = sum(by[a].score > r.over for a in VOTERS)
        vetoed = [by[a] for a in VOTERS if by[a].veto]
        if vetoed:
            strong = sum(by[a].score > r.override_score for a in VOTERS if not by[a].veto)
            if not (r.override_on and strong >= r.override_n):
                return skip(coin, f"{vetoed[0].agent[3:]} veto: {vetoed[0].reasons[0][:60]}", vs, ws)
        last_skip = self.skipped.get(coin)
        if last_skip and self.cooling(coin, now):
            mins = int((r.cooldown - (now - last_skip)).total_seconds() // 60) + 1
            return skip(coin, f"skipped {int((now - last_skip).total_seconds() // 60)} min ago: no trade for "
                              f"{mins} more min", vs, ws)
        size_full = float(risk.levels.get("size_usd", 0.0))
        stop = risk.levels.get("stop_pct")
        tail = f"{summary(by)} | stop -{stop:.1f}%" if stop is not None else summary(by)
        if ws >= r.min_wscore and over >= r.min_over:
            mult = 1.0 if ws >= r.full else r.reduced_mult
            return Decision(coin, "BUY", ws, round(size_full * mult, 2), tail + ("" if mult == 1 else f" | x{mult:g}"),
                            vs)
        if ws >= r.watch and coin in self.watching and now - self.watching[coin] >= r.watch_recheck:
            return skip(coin, f"watched {r.watch_recheck.total_seconds() / 60:.0f} min, never crossed "
                              f"{r.min_wscore:g}", vs, ws)
        if ws >= r.watch:
            return Decision(coin, "WATCH", ws, 0.0, f"{ws:.2f} in the watch band ({over} of 6 over {r.over:g})", vs)
        low = min(VOTERS, key=lambda a: by[a].score)
        return skip(coin, f"{ws:.2f} < {r.watch:g}, lowest {short(by[low])}", vs, ws)


def had_setup(votes: Sequence[Vote]) -> bool:
    """A skip only starts the 15-min no-trade window when there was a live chart setup to skip. "No breakout"
    every 5 s is not a decision about a trade."""
    return any(v.agent.startswith("04") and v.levels.get("grade") for v in votes)


def skip(coin: str, why: str, votes: tuple[Vote, ...], ws: float = 0.0) -> Decision:
    return Decision(coin, "SKIP", ws, 0.0, why, votes)


def chat_line(d: Decision) -> str:
    if d.action == "BUY":
        return f"CHIEF BUY {d.coin} ${d.size_usd:,.0f} | {d.wscore:.2f} | {d.why}"
    return f"CHIEF {d.action} {d.coin} | {d.why}"


def exit_share(signals: Sequence[str], r: ChiefRules) -> float:
    """Exits that aren't automatic: whale dump, regime flipping to RISK-OFF, p_win under chief.exit_p_win on an open
    position. One signal closes 50%, two or more close all. Returns the share to close, 0..1."""
    n = len(set(signals))
    return 0.0 if n == 0 else (r.exit_one_pct / 100 if n == 1 else 1.0)


def exit_signals(coin: str, *, dump: bool, regime: str, prev_regime: str, p_win: float | None, r: ChiefRules
                 ) -> list[str]:
    out = []
    if dump:
        out.append("whale dump")
    if regime == "RISK-OFF" and prev_regime != "RISK-OFF":
        out.append("regime flipped to RISK-OFF")
    if p_win is not None and p_win < r.exit_p:
        out.append(f"p_win {p_win:.2f} < {r.exit_p:g}")
    if out:
        log.info(f"CHIEF EXIT {coin} | {'; '.join(out)}")
    return out
