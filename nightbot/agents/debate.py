"""Agent 08 Bull vs Bear (page 11): say out loud why this trade could fail.

Bull and Bear get the same votes and data of agents 01-07 and each write the best case in max 3 reasons.
Every reason quotes a number from the data; a judge function (no LLM) scores the sides:
  each reason: +1 if it quotes a number, +1 if that number passes the agent's own rule, -2 if it quotes nothing
  score = bull / (bull + bear)
Fewer than 2 valid reasons on either side: vote no. It never sees the Chief's decision (the Chief runs after it)
and never argues about coins that aren't on the shortlist.
"""

from __future__ import annotations

import concurrent.futures
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

import structlog

from agents.base import Agent, Ctx, Side, Vote
from core.config import Config

log = structlog.get_logger(agent="08 Debate")
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
Llm = Callable[[str, Sequence[str]], Sequence[str]]     # (side, rule-based texts) -> plain-word texts


@dataclass(frozen=True)
class Reason:
    side: str                         # bull | bear
    key: str                          # what it is about, e.g. "fake_break" (the Sunday replay check counts these)
    text: str
    number: float | None              # the number it quotes from the data (None = quotes nothing)
    passes: bool                      # that number passes the agent's own rule
    facts: tuple[float, ...] = ()     # every number the text may quote (LLM check)

    @property
    def points(self) -> int:
        if self.number is None:
            return -2
        return 1 + int(self.passes)

    @property
    def valid(self) -> bool:
        return self.number is not None


@dataclass(frozen=True)
class DebateRules:
    max_reasons: int
    min_valid: int
    fb_window: timedelta
    llm_enabled: bool
    llm_tokens: int
    llm_timeout: float
    max_s: float
    btc_near_atr: float
    one_whale_pct: float
    rsi_lean: float
    rsi_max: float
    vol_mult: float
    break_atr: float
    wick_max: float
    ratio: float
    max_cost: float
    funding_crowded: float
    min_p: float
    sent_base: float
    res_bars: int
    atr_n: int
    regime_mult: Mapping[str, float]
    yes_bar: float
    suggest_wins: int

    @classmethod
    def from_config(cls, cfg: Config) -> DebateRules:
        g = cfg.get
        return cls(max_reasons=g("debate.max_reasons"), min_valid=g("debate.min_valid_reasons"),
                   fb_window=timedelta(hours=g("debate.fake_break_window_h")), llm_enabled=g("debate.llm_enabled"),
                   llm_tokens=g("debate.llm_max_tokens"), llm_timeout=g("debate.llm_timeout_s"),
                   max_s=g("debate.max_s"), btc_near_atr=g("debate.btc_near_atr"),
                   one_whale_pct=g("debate.one_whale_pct"), rsi_lean=g("debate.rsi_lean"),
                   rsi_max=g("chart.rsi_max"), vol_mult=g("chart.volume_mult"), break_atr=g("chart.break_atr"),
                   wick_max=g("chart.wick_max_pct"), ratio=g("flow.bid_ask_ratio"),
                   max_cost=g("flow.max_cost_round_trip_pct"), funding_crowded=g("flow.funding_crowded_pct_8h"),
                   min_p=g("forecast.min_p_win"), sent_base=g("sentiment.base"),
                   res_bars=g("chart.resistance_bars_15m"), atr_n=g("chart.atr_period"),
                   regime_mult=g("risk.regime_mult"),
                   yes_bar=g("chief.agent_over_score"), suggest_wins=g("debate.bear_rule_suggest_wins"))


def k(usd: float) -> str:
    return f"${usd / 1e3:,.0f}k"


def by_agent(votes: Sequence[Vote]) -> dict[str, Vote]:
    """Votes keyed by their number: "03".."07"."""
    return {v.agent[:2]: v for v in votes}


def says_yes(v: Vote | None, r: DebateRules) -> bool:
    return v is not None and not v.veto and v.score > r.yes_bar


# ---------- the standard bear checks (always asked) ----------

def btc_resistance(btc_bars: Mapping[str, Sequence[Any]] | None, now: datetime, r: DebateRules
                   ) -> tuple[float, float] | None:
    """(BTC distance under its own resistance in 1h ATR, the level). Resistance = chart's rule on BTC: the
    highest high of the last N closed 15m bars. Negative = BTC is above it. None = no candles."""
    if not btc_bars:
        return None
    c15 = [b for b in btc_bars.get("15m", ()) if b.ts + timedelta(minutes=15) <= now]
    h1 = [b for b in btc_bars.get("1h", ()) if b.ts + timedelta(hours=1) <= now]
    n_atr = r.atr_n
    if len(c15) < r.res_bars + 1 or len(h1) < n_atr + 1:
        return None
    level = max(b.h for b in c15[-r.res_bars - 1:-1])
    trs = [max(b.h - b.l, abs(b.h - p.c), abs(b.l - p.c)) for p, b in zip(h1[-n_atr - 1:-1], h1[-n_atr:], strict=True)]
    atr = sum(trs) / len(trs)
    return ((level - c15[-1].c) / atr if atr > 0 else 0.0), level


def standard_checks(ctx: Ctx, v: Mapping[str, Vote], r: DebateRules) -> tuple[list[Reason], dict[str, str]]:
    """The five questions the Bear always asks. Each answer is kept for the dashboard, reasons only with a number."""
    d, now, out, answers = ctx.data, ctx.now, [], {}
    btc = btc_resistance(d.get("btc_bars"), now, r)
    if btc is None:
        answers["btc_near_resistance"] = "no data"
    else:
        dist, level = btc
        near = 0 <= dist <= r.btc_near_atr
        answers["btc_near_resistance"] = f"{'yes' if near else 'no'}: {dist:.2f} ATR under {level:g}"
        if near:
            out.append(Reason("bear", "btc_near_resistance", f"BTC {dist:.1f} ATR under its resistance {level:g}",
                              round(dist, 2), True, (round(dist, 2), level)))
    fbs = [t for t in d.get("false_breaks", ()) if timedelta(0) <= now - t <= r.fb_window]
    if fbs:
        h = (now - max(fbs)).total_seconds() / 3600
        answers["fake_break_48h"] = f"yes: {len(fbs)}, last {h:.0f}h ago"
        out.append(Reason("bear", "fake_break", f"fake break {h:.0f}h ago" + (f" ({len(fbs)} in 48h)" if len(fbs) > 1
                          else ""), round(h), True, (round(h), len(fbs), r.fb_window.total_seconds() / 3600)))
    else:
        answers["fake_break_48h"] = "no"
    wl = v["03"].levels if "03" in v else {}
    buy, top = wl.get("buy_usd", 0), wl.get("top_buy_usd", 0)
    if buy > 0:
        share = top / buy * 100
        one = share > r.one_whale_pct
        answers["one_whale_only"] = f"{'yes' if one else 'no'}: largest buy {share:.0f}% of {k(buy)}"
        if one:
            out.append(Reason("bear", "one_whale", f"1 whale = {share:.0f}% of buys ({k(top)})", round(share), True,
                              (round(share), round(top / 1e3), round(buy / 1e3))))
    else:
        answers["one_whale_only"] = "no whale buys"
    fl = v["05"].levels if "05" in v else {}
    funding = fl.get("funding_8h")
    if funding is None:
        answers["funding_crowded"] = "no data (spot, no perps)"
    else:
        crowded = funding > r.funding_crowded
        answers["funding_crowded"] = f"{'yes' if crowded else 'no'}: {funding:.3f}%/8h"
        if crowded:
            out.append(Reason("bear", "funding_crowded", f"funding {funding:.3f}%/8h crowded", funding, True,
                              (funding, r.funding_crowded)))
    unlock = (v["07"].levels if "07" in v else {}).get("unlock_in_h")
    answers["unlock_soon"] = f"yes: in {unlock:.0f}h" if unlock is not None else "none announced"
    if unlock is not None:
        out.append(Reason("bear", "unlock", f"unlock in {unlock:.0f}h", round(unlock), True, (round(unlock),)))
    return out, answers


# ---------- both sides' cases from agents 02-07 ----------

Sides = tuple[list[Reason], list[Reason]]


def lean(good: bool, key: str, text: str, number: float, passes: bool, facts: tuple[float, ...], out: Sides  # noqa: PLR0917
         ) -> None:
    """Put the reason on the side its number leans to."""
    (out[0] if good else out[1]).append(Reason("bull" if good else "bear", key, text, number, passes, facts))


def chart_case(c: Vote | None, r: DebateRules, out: Sides) -> None:
    cl = c.levels if c else {}
    if c is None or not cl.get("grade"):
        return
    g, checks = cl["grade"], cl.get("checks", {})
    if g in ("A", "B"):
        lean(True, "chart_grade", f"grade {g} ({c.score:.2f})", c.score, says_yes(c, r), (round(c.score, 2),), out)
    vr, st, rsi, wick = cl["vol_ratio"], cl["strength_atr"], cl["rsi"], cl["wick_pct"]
    vol_ok = bool(checks.get("volume"))
    lean(vol_ok, "volume", f"vol x{vr:.1f}" + ("" if vol_ok else f" < x{r.vol_mult:g}"), vr, True,
         (round(vr, 1), r.vol_mult), out)
    if checks.get("break"):
        lean(True, "break", f"close +{st:.2f} ATR over {cl['resistance']:g}", st, True,
             (round(st, 2), cl["resistance"]), out)
    if rsi >= r.rsi_lean:
        lean(False, "rsi", f"RSI {rsi:.0f}", rsi, rsi >= r.rsi_max, (round(rsi), r.rsi_max), out)
    if wick >= r.wick_max:
        lean(False, "wick", f"upper wick {wick:.0f}% of the candle", wick, True, (round(wick), r.wick_max), out)
    room = cl.get("room_atr")
    if room is not None and not checks.get("magnet_clear", True):
        lean(False, "magnet", f"volume magnet {room:.1f} ATR above", room, True, (round(room, 1),), out)
    e21, e50 = cl.get("ema21_1h"), cl.get("ema50_1h")
    if not cl.get("trend_1h") and e21 is not None and e50 is not None:
        lean(False, "trend_1h", f"1h EMA21 {e21:.4g} under EMA50 {e50:.4g}", e21, g != "A",
             (float(f"{e21:.4g}"), float(f"{e50:.4g}")), out)


def whale_case(w: Vote | None, r: DebateRules, out: Sides) -> None:
    wl = w.levels if w else {}
    buy, sell = wl.get("buy_usd", 0), wl.get("sell_usd", 0)
    if buy > sell:
        lean(True, "whales", f"whales {k(buy)} vs {k(sell)}", buy, says_yes(w, r),
             (round(buy / 1e3), round(sell / 1e3)), out)
    elif sell > 0:
        lean(False, "whale_sells", f"whale sells {k(sell)} vs buys {k(buy)}", sell, bool(w and w.veto),
             (round(sell / 1e3), round(buy / 1e3)), out)


def flow_case(f: Vote | None, r: DebateRules, out: Sides) -> None:
    fl = f.levels if f else {}
    ratio, cost = fl.get("bid_ask_ratio"), fl.get("cost_rt_pct")
    if ratio is not None and ratio > 1:
        lean(True, "book", f"bids {ratio:.1f}x asks", ratio, ratio >= r.ratio, (round(ratio, 1), r.ratio), out)
    elif ratio is not None and ratio > 0:
        inv = 1 / ratio
        lean(False, "book", f"asks {inv:.1f}x bids", inv, inv >= r.ratio, (round(inv, 1), r.ratio), out)
    if cost is not None:
        ok = cost <= r.max_cost
        lean(ok, "cost", f"cost {cost:.2f}% round trip {'<=' if ok else '>'} {r.max_cost:g}%", cost, True,
             (round(cost, 2), r.max_cost), out)


def other_cases(ctx: Ctx, v: Mapping[str, Vote], r: DebateRules, out: Sides) -> None:
    p = (v["06"].levels if "06" in v else {}).get("p_win")
    if p is not None:
        hi = p >= r.min_p
        lean(hi, "p_win", f"p_win {p:.2f} {'>=' if hi else '<'} {r.min_p:g}", p, True, (round(p, 2), r.min_p), out)
    s = v.get("07")
    if s is not None and s.levels:
        sc = s.levels.get("score", s.score)
        if s.veto:
            lean(False, "news", f"hard flag: {str(s.levels.get('flags'))[:50]}", sc, True, (round(sc, 2),), out)
        elif sc != r.sent_base:
            lean(sc > r.sent_base, "news", f"sentiment {sc:.2f}", sc, sc > r.sent_base, (round(sc, 2),), out)
    regime = str(ctx.data.get("regime", ""))
    if regime in r.regime_mult:
        mult = r.regime_mult[regime]
        lean(mult >= 1, "regime", f"regime {regime}, size x{mult:g}", mult, mult >= 1 or mult == 0, (mult,), out)


def cases(ctx: Ctx, v: Mapping[str, Vote], r: DebateRules) -> Sides:
    """Every reason either side could give, in priority order. Nothing that isn't in the votes or data."""
    out: Sides = ([], [])
    chart_case(v.get("04"), r, out)
    whale_case(v.get("03"), r, out)
    flow_case(v.get("05"), r, out)
    other_cases(ctx, v, r, out)
    return out


def best(reasons: Sequence[Reason], n: int) -> list[Reason]:
    """The strongest n: most points first, then the order they were found in."""
    return sorted(reasons, key=lambda x: -x.points)[:n]


# ---------- the optional LLM (only if the owner says so) ----------

def grounded(text: str, facts: Sequence[float]) -> bool:
    """Every number in the text must be one of the facts (any rounding). No number at all: not grounded."""
    nums = [float(x.replace(",", "")) for x in NUMBER.findall(text)]
    if not nums:
        return False

    return all(any(round(f, decimals(x)) == round(x, decimals(x)) for f in facts) for x in nums)


def decimals(x: float) -> int:
    s = f"{x:g}"
    return len(s.split(".")[1]) if "." in s else 0


def plain_words(side: str, reasons: list[Reason], llm: Llm | None, r: DebateRules, coin: str) -> list[Reason]:
    """LLM rewrites the texts. A text that adds a fact not in the data: reason dropped, logged "made up".
    Timeout or error: the rule-based text stays."""
    if llm is None or not r.llm_enabled or not reasons:
        return reasons
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        texts = list(pool.submit(llm, side, [x.text for x in reasons]).result(timeout=r.llm_timeout))
    except Exception as err:  # noqa: BLE001 - timeout or broken model: keep the rule-based text
        log.warning("llm failed: rule-based text", side=side, error=type(err).__name__)
        return reasons
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    out = []
    for x, t in zip(reasons, texts, strict=False):
        if grounded(t, x.facts):
            out.append(replace(x, text=t))
        else:
            log.warning("made up", coin=coin, side=side, text=t, data=x.text)
    return out


# ---------- the agent ----------

@dataclass
class Debate(Agent):
    """Reads ctx.data["votes"] (agents 03-07), "regime", "btc_bars", "false_breaks", optional "shortlist"."""

    rules: DebateRules
    llm: Llm | None = None
    name: str = "08 Debate"
    clock: Callable[[], float] = field(default=time.monotonic)

    def run(self, ctx: Ctx) -> Vote:
        start, r = self.clock(), self.rules
        shortlist = ctx.data.get("shortlist")
        if shortlist is not None and ctx.coin not in shortlist:
            return self.no(ctx, "not on the shortlist: no debate")
        votes = ctx.data.get("votes")
        if not votes:
            return self.no(ctx, "no votes from agents 03-07")
        v = by_agent(votes)
        bull_all, bear_all = cases(ctx, v, r)
        std, answers = standard_checks(ctx, v, r)
        bull = plain_words("bull", best(bull_all, r.max_reasons), self.llm, r, ctx.coin)
        bear = plain_words("bear", best(std + bear_all, r.max_reasons), self.llm, r, ctx.coin)
        if self.clock() - start > r.max_s:
            return self.no(ctx, f"late: debate over {r.max_s:g} s")
        return judge(ctx.coin, bull, bear, answers, r, name=self.name)

    def no(self, ctx: Ctx, why: str) -> Vote:
        return Vote(self.name, ctx.coin, "none", 0.0, False, (why,), 0.0)


def judge(coin: str, bull: Sequence[Reason], bear: Sequence[Reason], answers: Mapping[str, str], r: DebateRules,
          *, name: str = "08 Debate") -> Vote:
    bp, ap = sum(x.points for x in bull), sum(x.points for x in bear)
    nb, na = sum(x.valid for x in bull), sum(x.valid for x in bear)
    levels: dict[str, Any] = {
        "bull": [x.text for x in bull], "bear": [x.text for x in bear], "bull_pts": bp, "bear_pts": ap,
        "strongest_bull": bull[0].text if bull else None, "strongest_bear": bear[0].text if bear else None,
        "strongest_bear_key": bear[0].key if bear else None, "checks": dict(answers)}
    lines = (f"BULL: {'; '.join(levels['bull']) or '-'}", f"BEAR: {'; '.join(levels['bear']) or '-'}")
    if nb < r.min_valid or na < r.min_valid:
        why = f"no debate: bull {nb} valid, bear {na} valid (need {r.min_valid} each) -> no"
        log.info(f"08 Debate {coin} {why}", bull=levels["bull"], bear=levels["bear"])
        return Vote(name, coin, "none", 0.0, False, (why, *lines), 0.0, levels={**levels, "score": 0.0})
    score = round(max(bp, 0) / (max(bp, 0) + max(ap, 0)), 4) if max(bp, 0) + max(ap, 0) > 0 else 0.0
    side: Side = "buy" if score > r.yes_bar else "none"
    head = f"{bp} vs {ap} -> {score:.2f}"
    log.info(f"08 Debate {coin} {head}", bull=levels["bull"], bear=levels["bear"])
    return Vote(name, coin, side, score, False, (head, *lines), 0.0, levels={**levels, "score": score})


def bear_rule_suggestions(strongest_bear_of_losses: Sequence[str | None], r: DebateRules) -> list[str]:
    """Sunday replay check: the strongest bear reason of each losing trade. A key that wins 5+ times is
    suggested as a new hard rule. Suggested only: every rule change goes through the owner."""
    counts: dict[str, int] = {}
    for key in strongest_bear_of_losses:
        if key:
            counts[key] = counts.get(key, 0) + 1
    return [f"suggest hard rule: '{key}' was the strongest bear reason in {n} losing trades"
            for key, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n >= r.suggest_wins]
