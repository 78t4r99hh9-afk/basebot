"""Starts the desk. On start it logs the config.yaml hash so every log knows which rules were live."""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import sqlite3
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from agents import forecast_train
from agents.base import Agent, Ctx, Vote, safe_run
from agents.chart import ChartReader, ChartRules, FalseBreakStore, chart_data
from agents.chief import Chief, ChiefRules, Weights
from agents.debate import Debate, DebateRules
from agents.flow import BookWatch, Fees, FlowRules, OrderFlow, night_profile, read_book
from agents.forecast import Forecaster, ForecastRules, Model, current_id
from agents.risk import Account, DeskState, KillSwitch, RiskManager, RiskRules, correlation, returns_1h
from agents.scanner import Scanner
from agents.sentiment import Announcements, Sentiment, SentimentRules, http_client, price_flat
from agents.whales import WhaleWatch, load_events, make_tape
from core import config, data, db, logs
from core.bus import Bus
from core.clock import LiveClock, to_local
from core.loop import LoopSettings, NightLoop, RegimeReading, idle_components
from core.night import Calendar
from core.regime import Regime, RegimeRules
from core.ws import Feed, FeedSettings
from exec import Executor, start_checks
from exec.orders import ExecRules, Precision
from manage.exits import ExitRules, HoldOver, record
from manage.positions import ExitFlags, PositionManager, reentry_block
from report import breakouts, push
from web import chart_card

log = structlog.get_logger(agent="desk")
ROOT = Path(__file__).resolve().parent
BACKFILLING: set[str] = set()
BACKFILL_TASKS: set[asyncio.Task[int]] = set()
NOT_BUILT: dict[str, int] = {}
MODELS = ROOT / "models"


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="main.py")
    p.add_argument("command", nargs="?", default="night")
    p.add_argument("--coins", default="", help="comma list, e.g. BTC,ETH (default: top N by volume)")
    p.add_argument("--top", type=int, default=5, help="how many coins when --coins is empty")
    p.add_argument("--minutes", type=float, default=10, help="data/scan: how long to run")
    p.add_argument("--days", type=int, default=0, help="backfill: days (0 = config data.backfill_days)")
    p.add_argument("--db", default=str(ROOT / "data" / "night.db"))
    p.add_argument("--night", default="", help="replay: night start date, e.g. 2026-12-01 (default: last night)")
    p.add_argument("--journal-db", default="", help="review: where the replayed night's rows go (default: memory)")
    p.add_argument("--candles-db", default="", help="web: where the candles are (default: --db)")
    p.add_argument("--at", default="", help="web: show the desk as of this UTC time (a replayed night)")
    p.add_argument("--n", type=int, default=0, help="replay: how many nights back (make replay N=60)")
    p.add_argument("--procs", type=int, default=4, help="replay: nights replayed at the same time")
    p.add_argument("--seasons", action="store_true", help="replay: also the 3 older blocks of 30 nights")
    p.add_argument("--config", default="", help="replay/compare: another config file, e.g. config.test.yaml")
    p.add_argument("--id", default="", help="model: the model id to roll back to, e.g. 2026-11-29")
    p.add_argument("--equity", type=float, default=0.0, help="night: paper equity until the broker exists")
    return p.parse_args(argv[1:])


async def pick_coins(ex: Any, cfg: config.Config, wanted: str, top: int) -> list[str]:
    """Explicit list, or the top N pairs by 24h volume, stablecoins out. Scanner replaces this (step 5)."""
    if wanted:
        return [c.strip().upper() for c in wanted.split(",") if c.strip()]
    quote, stables = cfg.get("desk.quote"), set(cfg.get("scanner.stablecoins"))
    tickers = await ex.fetch_tickers()
    vols = [(float(t.get("quoteVolume") or 0), s.split("/")[0]) for s, t in tickers.items()
            if s.endswith(f"/{quote}") and s.split("/")[0] not in stables]
    return [c for _, c in sorted(vols, reverse=True)[:top]]


async def refresh_symbols(ex: Any, con: sqlite3.Connection, cfg: config.Config, coins: list[str]) -> None:
    markets = await ex.load_markets(reload=True)
    now = LiveClock().now()
    for coin in coins:
        m = markets[data.symbol(coin, cfg.get("desk.quote"))]
        db.upsert_symbol(con, data.symbol_row(data.coin_of(m, cfg.get("data.symbol_map")), m, now))


async def run_data(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 3 proof run: backfill (resumable), live feed on N coins for M minutes, then row counts."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con = db.connect(args.db)
    try:
        coins = await pick_coins(ex, cfg, args.coins, args.top)
        await refresh_symbols(ex, con, cfg, coins)
        days = args.days or cfg.get("data.backfill_days")
        await data.backfill(ex, con, LiveClock(), coins=coins, quote=cfg.get("desk.quote"), days=days,
                            tfs=cfg.get("data.candle_tfs_built"))
        log.info("feed start", coins=coins, minutes=args.minutes)
        feed = Feed(ex, con, Bus(), LiveClock(), FeedSettings.from_config(cfg), coins,
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                    data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))
        await feed.run(args.minutes * 60)
        log.info("row counts", **db.counts(con))
        log.info("bus events waiting", n=len(feed.bus))
    finally:
        await ex.close()
    return 0


async def run_backfill(cfg: config.Config, args: argparse.Namespace) -> int:
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con = db.connect(args.db)
    try:
        coins = await pick_coins(ex, cfg, args.coins, args.top)
        days = args.days or cfg.get("data.backfill_days")
        await data.backfill(ex, con, LiveClock(), coins=coins, quote=cfg.get("desk.quote"), days=days,
                            tfs=cfg.get("data.candle_tfs_built"))
        log.info("row counts", **db.counts(con))
    finally:
        await ex.close()
    return 0


def schedule_maintenance(cfg: config.Config, con: sqlite3.Connection) -> Any:
    """Wall-clock jobs (APScheduler): daily prune at the vacuum hour, VACUUM on the vacuum day (page 3)."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler  # noqa: PLC0415

    tz, (hour, minute) = cfg.get("desk.timezone"), map(int, cfg.get("data.vacuum_at").split(":"))
    keep = {"1m": cfg.get("data.keep_days_1m"), "5m": cfg.get("data.keep_days_5m")}
    sched = AsyncIOScheduler(timezone=tz)
    sched.add_job(lambda: log.info("prune", removed=db.prune(con, LiveClock().now(), keep)),
                  "cron", hour=hour, minute=minute)
    sched.add_job(lambda: db.vacuum(con), "cron", day_of_week=cfg.get("data.vacuum_weekday")[:3],
                  hour=hour, minute=minute + 1)
    sched.start()
    return sched


async def follow_shortlist(scanner: Scanner, feed: Feed, ex: Any, con: sqlite3.Connection, cfg: config.Config,
                           *, minutes: float | None = None) -> None:
    """Every minute: rescan, point the feed at BTC + the shortlist, backfill any coin new to the db.

    Backfill runs on its own connection (capped at data.backfill_max_rps) so it never delays live requests.
    """
    clock, every = LiveClock(), cfg.get("loop.scanner_every_min") * 60
    bf = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    end = None if minutes is None else clock.now() + timedelta(minutes=minutes)
    try:
        while end is None or clock.now() < end:
            started = clock.now()
            await scan_once(scanner, feed, ex, bf, con=con, cfg=cfg)
            elapsed = (clock.now() - started).total_seconds()
            await clock.sleep(max(0.0, every - elapsed))
    finally:
        for t in list(BACKFILL_TASKS):
            t.cancel()
        await asyncio.gather(*BACKFILL_TASKS, return_exceptions=True)
        await bf.close()


def done_backfilling(coin: str, task: asyncio.Task[int]) -> None:
    BACKFILLING.discard(coin)
    BACKFILL_TASKS.discard(task)


async def scan_once(scanner: Scanner, feed: Feed, ex: Any, bf: Any, *, con: sqlite3.Connection,
                    cfg: config.Config) -> None:
    clock = LiveClock()
    try:
        t0 = clock.now()
        await scanner.refresh(t0)
        log.info("scan took", seconds=round((clock.now() - t0).total_seconds(), 1))
        added, removed = feed.set_coins(["BTC", *[c for c in scanner.coins() if c != "BTC"]])
        if added or removed:
            log.info("feed follows shortlist", added=added, removed=removed)
            await refresh_symbols(ex, con, cfg, added)
        for coin in added:
            if coin not in BACKFILLING:          # resumable: a coin back on the list only fills its gap
                BACKFILLING.add(coin)
                task = asyncio.create_task(data.backfill_coin(
                    bf, con, clock, coin=coin, quote=cfg.get("desk.quote"), days=cfg.get("data.backfill_days"),
                    tfs=cfg.get("data.candle_tfs_built"), batch=300))
                BACKFILL_TASKS.add(task)
                task.add_done_callback(functools.partial(done_backfilling, coin))
    except Exception as err:  # noqa: BLE001 - a failed scan keeps the last shortlist
        log.error("scanner refresh failed", error=f"{type(err).__name__}: {err}")


async def run_scan(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 5 proof: feed + Scanner every minute + Regime every 15 min, live, then the shortlist and regime."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, clock = db.connect(args.db), LiveClock()
    try:
        await refresh_symbols(ex, con, cfg, ["BTC"])
        await data.backfill(ex, con, clock, coins=["BTC"], quote=cfg.get("desk.quote"),
                            days=cfg.get("data.backfill_days"), tfs=cfg.get("data.candle_tfs_built"))
        bus = Bus()
        feed = Feed(ex, con, bus, clock, FeedSettings.from_config(cfg), ["BTC"],
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                    data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))
        tape = make_tape(cfg, con, bus, clock)
        feed.trade_hooks.append(tape.on_trade)
        scanner, regime = Scanner.from_config(ex, cfg), Regime(RegimeRules.from_config(cfg))
        every = timedelta(minutes=cfg.get("loop.regime_every_min"))

        async def regime_loop() -> None:
            while True:
                regime.reading(con, clock.now(), every)
                await clock.sleep(every.total_seconds())

        tasks = [asyncio.create_task(t) for t in (feed.run(None), regime_loop())]
        await follow_shortlist(scanner, feed, ex, con, cfg, minutes=args.minutes)
        regime.reading(con, clock.now(), every)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        report_scan(scanner, regime)
        report_whales(con, tape, scanner.coins(), clock.now())
    finally:
        await ex.close()
    return 0


async def run_chart(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 7 proof: candles brought up to now, today's breakouts graded, the last 3 shown, one chart card."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, clock, cal, r = db.connect(args.db), LiveClock(), Calendar.from_config(cfg), ChartRules.from_config(cfg)
    try:
        coins = [c.strip().upper() for c in args.coins.split(",") if c.strip()] or [
            row[0] for row in con.execute("SELECT DISTINCT coin FROM candles WHERE tf='15m' ORDER BY coin")]
        await data.backfill(ex, con, clock, coins=coins, quote=cfg.get("desk.quote"),
                            days=cfg.get("data.backfill_days"), tfs=cfg.get("data.candle_tfs_built"))
    finally:
        await ex.close()
    now = clock.now()
    local = to_local(now, cal.tz)
    today = local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)
    found = [g for c in coins for g in breakouts.graded_breaks(con, c, cal, r, since=today, now=now)]
    found.sort(key=lambda g: g.brk.ts)
    log.info(f"BREAKOUTS today ({local:%a %b %d} {cal.tz})", coins=len(coins), found=len(found),
             grades={k: sum(g.grade == k for g in found) for k in "ABC"})
    for g in found[-3:]:
        fails = [k for k, ok in g.checks.items() if not ok]
        log.info(f"  {to_local(g.brk.ts, cal.tz):%H:%M} {g.brk.coin:<7} {g.line()}  [{g.brk.outcome}]"
                 + (f"  fails: {', '.join(fails)}" if fails else ""))
    if found:
        pick = min(found[-3:], key=lambda g: ("ABC".index(g.grade), -g.score))
        bars15 = chart_data(con, pick.brk.coin, now, cal.last_start(now), r)["15m"]
        out = ROOT / "data" / "charts" / f"{pick.brk.coin}-{pick.brk.ts:%Y%m%d-%H%M}.svg"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(chart_card.svg(breakouts.card_for(pick, bars15, r, before=40, after=16)))
        log.info("chart card", path=str(out.relative_to(ROOT)))
    return 0


async def run_flow(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 8 proof: one Scanner pass, watch the shortlist's live books for --minutes, then book stats per coin."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, clock, bus = db.connect(args.db), LiveClock(), Bus()
    try:
        scanner = Scanner.from_config(ex, cfg)
        await scanner.refresh(clock.now())
        coins = scanner.coins()
        feed = Feed(ex, con, bus, clock, FeedSettings.from_config(cfg), coins,
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                    data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))
        desk = wire_agents(cfg, con, bus, clock, feed)
        await desk.fees.refresh(ex, data.symbol("BTC", cfg.get("desk.quote")), clock.now(),
                                have_keys=config.has_env("API_KEY"))
        await feed.run(args.minutes * 60)
        report_flow(desk, coins, clock.now())
    finally:
        await ex.close()
    return 0


def report_flow(desk: Desk, coins: list[str], now: datetime) -> None:
    flow = next(a for a in desk.agents if isinstance(a, OrderFlow))
    rows = []
    for coin in coins:
        v = flow.run(Ctx(coin, now, desk.ctx_data(coin, now)))
        view = desk.books.view(coin, now)
        slips = read_book(view, flow.rules.test_sizes, desk.fees.pct, flow.rules, desk.fees.style).slips if view else {}
        rows.append((v.levels.get("slip_est_pct") if v.levels else None, coin, v, slips))
    rows.sort(key=lambda r: (r[0] is None, r[0] or 0.0))
    log.info("ORDER FLOW, sorted by slippage at the planned size", style=desk.fees.style, fee_pct=desk.fees.pct,
             fee_source=desk.fees.source, planned_size_usd=max(flow.rules.test_sizes))
    for _, coin, v, slips in rows:
        lv = v.levels or {}
        s = " / ".join(f"{x:.3f}%" if x is not None else "thin" for x in slips.values()) or "-"
        dep = lv.get("depth_1pct_usd") or [0, 0]
        cost = lv.get("cost_rt_pct")
        depth = f"${dep[0] / 1e3:>5.0f}k/${dep[1] / 1e3:<5.0f}k"
        log.info(f"  {coin:<7} spread {lv.get('spread_pct', 0):.3f}%  depth1% {depth}"
                 f" slip $500/$2k/$10k {s}  cost rt {cost:.2f}%  spoofs {lv.get('spoof_walls', 0)}"
                 f"  -> {v.score:.2f}{' VETO' if v.veto else ''}" if lv else f"  {coin:<7} {v.reasons[0]}")
        if v.veto:
            log.info(f"           {'; '.join(r for r in v.reasons[1:] if r)}")


def run_train(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 9: train the Forecaster, walk-forward report, calibration table, gates. Never during the night."""
    res = train_once(cfg, args.db)
    rep, f = res.report, forecast_train.fmt
    wf = rep["wf"]
    log.info("TRAINED", model_id=res.model_id, coins=len(rep["coins"]), samples=rep["samples"],
             days=f"{rep['train_days']} of the {rep['page_days']} the page asks for",
             base_rate=f(rep["base_rate"]), active=res.activated, why=res.why)
    log.info(f"WALK-FORWARD (test windows only): {wf['windows']} windows, {wf['n']} test samples, "
             f"Brier {f(wf['brier'], 3)}, AUC {f(wf['auc'])}, base rate {f(wf['base_rate'])}, "
             f"p>={ForecastRules.from_config(cfg).min_p} said yes {wf['yes_n']}x, hit {f(wf['yes_hit'])}")
    for w in rep["windows"]:
        log.info(f"  train {w['train'][0]}..{w['train'][1]}  test {w['test'][0]}..{w['test'][1]}  n {w['n']:>4}"
                 f"  Brier {f(w['brier'], 3)}  AUC {f(w['auc'])}  yes {w['yes_n']} hit {f(w['yes_hit'])}")
    cal_ = rep["calibration"]
    log.info(f"CALIBRATION (pooled test windows) passed={cal_['passed']} {cal_['why']}")
    for b in cal_["bins"]:
        mark = "ok" if b["ok"] else ("OFF" if b["ok"] is False else "too few")
        log.info(f"  bin {b['lo']:.1f}-{b['hi']:.1f}  n {b['n']:>4}  mean p {f(b['mean_p'])}  hit {f(b['hit'])}"
                 f"  {mark}")
    if not res.activated:
        push.send("problem", f"Forecaster model {res.model_id} not activated: {res.why}")
    return 0


def run_model(args: argparse.Namespace) -> int:
    """make model ID=...: roll back to a saved model."""
    if not args.id:
        log.info("models", current=current_id(MODELS), saved=sorted(p.stem for p in MODELS.glob("*.lgb")))
        return 0
    forecast_train.rollback(MODELS, args.id)
    log.info("model rolled back", current=args.id)
    return 0


def report_whales(con: sqlite3.Connection, tape: Any, coins: list[str], now: Any) -> None:
    """Step 6 proof: the biggest 5 whale events of the last hour, then Whale Watch's vote per coin."""
    events = load_events(con, None, now - timedelta(hours=1))
    log.info("WHALES last hour", events=len(events), coins=len({e.coin for e in events}),
             buys=sum(e.side == "buy" for e in events), sells=sum(e.side == "sell" for e in events))
    for i, e in enumerate(sorted(events, key=lambda e: -e.usd)[:5], 1):
        log.info(f"  {i}. {e.coin:<7} {e.kind:<7} {e.side:<4} ${e.usd:>10,.0f} @ {e.px:g}  {e.ts:%H:%M:%S} UTC")
    agent = WhaleWatch(tape.rules)
    for coin in coins:
        v = agent.run(Ctx(coin, now, {"whales": list(tape.events.get(coin, ())), "price": tape.last_px.get(coin)}))
        log.info(f"  vote {coin:<7} {v.score:.2f}{' VETO' if v.veto else ''}  {v.reasons[0]}")


def report_scan(scanner: Scanner, regime: Regime) -> None:
    log.info("SHORTLIST", coins=len(scanner.rows))
    for i, r in enumerate(scanner.rows, 1):
        log.info(f"  {i:>2}. {r.coin:<7} {r.score:.2f}  {r.why}  ({r.age_min} min on list)")
    changed = regime.changed_at.isoformat() if regime.changed_at else "since start"
    log.info(f"REGIME {regime.state}", reasons=list(regime.reasons), changed=changed)
    drops: dict[str, int] = {}
    for why in scanner.dropped.values():
        key = why.split(" $")[0].split(":")[0]
        drops[key] = drops.get(key, 0) + 1
    log.info("DROPPED", **drops)


@dataclass
class Desk:
    """The agents and the live state they read, built once for `make night` and the proof commands."""

    cal: Calendar
    tape: Any
    books: BookWatch
    fees: Fees
    flags: ExitFlags
    chart_rules: ChartRules
    agents: tuple[Agent, ...]
    ctx_data: Callable[[str, datetime], dict[str, Any]]
    forecaster: Forecaster
    news: Announcements
    judges: tuple[tuple[Agent, float], ...] = ()
    kill: KillSwitch | None = None
    state: DeskState | None = None


class NoBroker:
    """Until the order path exists (step 14) the desk holds nothing: the kill switch has nothing to close."""

    async def cancel_all(self) -> int:
        return 0

    async def close_all_market(self) -> list[str]:
        return []


def wire_risk(con: sqlite3.Connection, risk_rules: RiskRules, news: Announcements, equity: float
              ) -> tuple[KillSwitch, DeskState, Callable[[str, datetime], Account],
                         Callable[[str, datetime], dict[str, float | None]]]:
    """09 Risk's inputs: the (DRY paper) account, exchange status per coin, API errors, correlations, kill switch."""
    from dataclasses import replace  # noqa: PLC0415

    state = DeskState(ROOT / "data" / "desk_state.json")
    kill = KillSwitch(risk_rules, NoBroker(), state, push.send)
    acct = Account(cash_usd=equity, equity_night_start=equity, week_cut=state.week_cut())
    rets: dict[tuple[str, int], dict[datetime, float]] = {}

    def returns(coin: str, now: datetime) -> dict[datetime, float]:
        key = (coin, int(now.timestamp() // 3600))
        if key not in rets:
            rets[key] = returns_1h(con, coin, now, risk_rules.corr_days)
        return rets[key]

    def account(coin: str, now: datetime) -> Account:
        errors = kill.errors.count(now, risk_rules.api_veto_window)
        return replace(acct, exchange_ok=news.exchange_status(coin), api_errors=errors, week_cut=state.week_cut())

    def corr(coin: str, now: datetime) -> dict[str, float | None]:
        return {p.coin: correlation(returns(coin, now), returns(p.coin, now)) for p in acct.positions}

    return kill, state, account, corr


def wire_agents(cfg: config.Config, con: sqlite3.Connection, bus: Bus, clock: Any, feed: Feed, *,
                equity: float = 0.0) -> Desk:
    """Hook the agents' live inputs onto the feed and build what each tick hands them (loop thread only)."""
    cal, tape = Calendar.from_config(cfg), make_tape(cfg, con, bus, clock)
    feed.trade_hooks.append(tape.on_trade)
    flow_rules, chart_rules = FlowRules.from_config(cfg), ChartRules.from_config(cfg)
    books, fb_store = BookWatch(flow_rules), FalseBreakStore(con, chart_rules)
    fees = Fees(style=cfg.get("execution.order_style"))
    feed.book_hooks.append(books.on_book)
    profiles: dict[tuple[str, int], tuple[float, float] | None] = {}
    sent_rules, deb_rules = SentimentRules.from_config(cfg), DebateRules.from_config(cfg)
    risk_rules = RiskRules.from_config(cfg)
    news = Announcements(con, sent_rules, cfg.get("desk.quote"))
    kill, state, account, corr = wire_risk(con, risk_rules, news, equity)

    def chart_bars(coin: str, now: datetime) -> dict[str, Any] | None:
        try:
            bars = chart_data(con, coin, now, cal.last_start(now), chart_rules)
            fb_store.update(coin, bars, now)
            return bars
        except Exception as err:  # noqa: BLE001 - one broken input must not take the other agents down with it
            log.error("chart data failed", coin=coin, error=f"{type(err).__name__}: {err}")
            return None

    btc_cache: dict[str, Any] = {}

    def btc_bars(now: datetime) -> Any:
        minute = now.replace(second=0, microsecond=0)
        if btc_cache.get("at") != minute:
            btc_cache.update(at=minute, bars=chart_bars("BTC", now))
        return btc_cache["bars"]

    def ctx_data(coin: str, now: datetime) -> dict[str, Any]:
        bars = chart_bars(coin, now)
        key = (coin, int(now.timestamp() // 3600))
        if key not in profiles:
            profiles[key] = night_profile(con, coin, now, flow_rules)
        return {"whales": list(tape.events.get(coin, ())), "price": tape.last_px.get(coin), "bars": bars,
                "btc_bars": btc_bars(now), "flow": books.view(coin, now), "fee_pct": fees.pct,
                "order_style": fees.style, "flow_profile": profiles[key], "size_usd": None,
                "sentiment": news.view(coin, now, price_flat(bars, now, sent_rules)),
                "false_breaks": fb_store.recent(coin, now, deb_rules.fb_window), "account": account(coin, now),
                "corr": corr(coin, now)}

    forecaster = Forecaster(ForecastRules.from_config(cfg), chart_rules, cal, load_current_model())
    agents = (WhaleWatch(tape.rules), ChartReader(chart_rules), OrderFlow(flow_rules), forecaster,
              Sentiment(sent_rules))
    judges = ((Debate(deb_rules), deb_rules.max_s), (RiskManager(risk_rules), deb_rules.max_s))
    return Desk(cal, tape, books, fees, ExitFlags(), chart_rules, agents, ctx_data, forecaster, news, judges, kill,
                state)


def load_current_model() -> Model | None:
    mid = current_id(MODELS)
    if mid is None:
        log.warning("no Forecaster model is active: 06 Forecast votes no until one passes its gates")
        return None
    log.info("forecaster model", model_id=mid)
    return Model.load(MODELS, mid)


def schedule_retrain(cfg: config.Config, db_path: str, desk: Desk) -> Any:
    """Every Sunday at forecast.retrain_at local, never during the night (page 9). Runs in a thread with its
    own db connection; the new model goes live only if it passes calibration and walk-forward."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler  # noqa: PLC0415

    hour, minute = map(int, cfg.get("forecast.retrain_at").split(":"))

    async def job() -> None:
        try:
            res = await asyncio.to_thread(train_once, cfg, db_path)
        except Exception as err:  # noqa: BLE001
            push.send("problem", f"Forecaster retrain failed: {type(err).__name__}: {err}")
            return
        if res.activated:
            desk.forecaster.model = load_current_model()
        else:
            push.send("problem", f"Forecaster model {res.model_id} not activated: {res.why}")

    sched = AsyncIOScheduler(timezone=cfg.get("desk.timezone"))
    sched.add_job(job, "cron", day_of_week=cfg.get("forecast.retrain_weekday")[:3], hour=hour, minute=minute)
    sched.start()
    return sched


def train_once(cfg: config.Config, db_path: str) -> forecast_train.TrainResult:
    ctx = (Calendar.from_config(cfg), ForecastRules.from_config(cfg), ChartRules.from_config(cfg))
    return forecast_train.train(db.connect(db_path), MODELS, LiveClock().now(), ctx=ctx,
                                rr=RegimeRules.from_config(cfg), config_hash=cfg.hash)


async def fee_loop(fees: Fees, ex: Any, clock: Any) -> None:
    """Taker fee from the exchange, refreshed daily (page 8). A failed refresh keeps the last value and says so."""
    while True:
        try:
            await fees.refresh(ex, data.symbol("BTC", "USD"), clock.now(), have_keys=config.has_env("API_KEY"))
        except Exception as err:  # noqa: BLE001
            log.error("fee refresh failed: keeping the last value", error=f"{type(err).__name__}: {err}",
                      taker_pct=fees.pct, source=fees.source)
        await clock.sleep(24 * 3600)


async def news_loop(news: Announcements, clock: Any) -> None:
    """Exchange announcements every sentiment.poll_every_min (page 10). Public endpoints, no keys."""
    async with http_client() as http:
        news.http = http
        while True:
            new = await news.poll(clock.now())
            if new:
                log.info("07 Sentiment: new announcements stored", count=new)
            await clock.sleep(news.rules.poll.total_seconds())


async def run_sentiment(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 10 proof: one Scanner pass, one poll of the announcement sources, a vote per shortlisted coin."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, clock, bus = db.connect(args.db), LiveClock(), Bus()
    try:
        scanner = Scanner.from_config(ex, cfg)
        await scanner.refresh(clock.now())
        coins = scanner.coins()
        feed = Feed(ex, con, bus, clock, FeedSettings.from_config(cfg), coins,
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                    data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))
        desk = wire_agents(cfg, con, bus, clock, feed)
        async with http_client() as http:
            desk.news.http = http
            new = await desk.news.poll(clock.now())
        now = clock.now()
        total = con.execute("SELECT COUNT(*), COUNT(DISTINCT coin) FROM posts").fetchone()
        log.info("ANNOUNCEMENTS", new=new, stored=total[0], coins=total[1], down=desk.news.down(now) or "none",
                 calls_this_hour=len(desk.news.budget.calls) if desk.news.budget else 0)
        agent = next(a for a in desk.agents if isinstance(a, Sentiment))
        log.info("SENTIMENT, current shortlist")
        for coin in coins:
            v = agent.run(Ctx(coin, now, desk.ctx_data(coin, now)))
            top = v.levels.get("top_headline")
            head = f'"{top["text"]}" ({top["source"]}, {top["ts"][:16]} UTC)' if top else "no headline in 8 days"
            log.info(f"  07 Sentiment {coin:<7} {v.score:.2f}{' VETO' if v.veto else ''}  {v.reasons[0]}")
            log.info(f"           top: {head}")
    finally:
        await ex.close()
    return 0


def debate_once(desk: Desk, coins: list[str], now: datetime, regime: str) -> list[Vote]:
    """Agents 03-07, then the judges with their votes: what the night loop does for one tick, minus the Chief."""
    out = []
    for coin in coins:
        data_ = {**desk.ctx_data(coin, now), "regime": regime}
        votes = [safe_run(a, Ctx(coin, now, data_)) for a in desk.agents]
        for judge, _ in desk.judges:
            votes.append(safe_run(judge, Ctx(coin, now, {**data_, "votes": tuple(votes), "shortlist": tuple(coins)})))
        out.append(votes[-1])
    return out


async def run_debate(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 11 proof: top up candles, watch the shortlist live for --minutes, debate every coin once a minute."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, clock, bus = db.connect(args.db), LiveClock(), Bus()
    try:
        scanner = Scanner.from_config(ex, cfg)
        await scanner.refresh(clock.now())
        coins = scanner.coins()
        try:                                                          # top up; slow coins keep filling later
            await asyncio.wait_for(data.backfill(ex, con, clock, coins=sorted({"BTC", *coins}),
                                                 quote=cfg.get("desk.quote"), days=cfg.get("data.backfill_days"),
                                                 tfs=cfg.get("data.candle_tfs_built")), args.minutes * 60)
        except TimeoutError:
            log.warning("backfill not finished for every coin: their charts may be short", minutes=args.minutes)
        feed = Feed(ex, con, bus, clock, FeedSettings.from_config(cfg), sorted({"BTC", *coins}),
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")),
                    data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min")))
        desk = wire_agents(cfg, con, bus, clock, feed)
        await desk.fees.refresh(ex, data.symbol("BTC", cfg.get("desk.quote")), clock.now(),
                                have_keys=config.has_env("API_KEY"))
        async with http_client() as http:
            desk.news.http = http
            await desk.news.poll(clock.now())
        regime, every = Regime(RegimeRules.from_config(cfg)), timedelta(minutes=cfg.get("loop.regime_every_min"))
        seen: list[tuple[datetime, Vote]] = []

        async def debates() -> None:
            await clock.sleep(30)                                     # let the books and tape fill first
            while True:
                now = clock.now()
                state = regime.reading(con, now, every).state
                seen.extend((now, v) for v in debate_once(desk, coins, now, state))
                await clock.sleep(60)

        task = asyncio.create_task(debates())
        await feed.run(args.minutes * 60)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        report_debates(seen)
    finally:
        await ex.close()
    return 0


def report_debates(seen: list[tuple[datetime, Vote]]) -> None:
    yes_bar = config.load().get("chief.agent_over_score")
    passed = sorted((x for x in seen if x[1].score > yes_bar), key=lambda x: -x[1].score)
    held = sorted((x for x in seen if 0 < x[1].score <= yes_bar), key=lambda x: x[1].score)
    empty = [x for x in seen if x[1].score == 0]
    log.info("DEBATES", total=len(seen), passed=len(passed), lost=len(held), no_debate=len(empty))
    for at, v in passed[:1] + held[:1] + empty[:1]:
        lv = v.levels or {}
        log.info(f"[{at:%H:%M:%S} UTC] 08 Debate {v.coin} {v.reasons[0]}")
        for line in v.reasons[1:]:
            log.info(f"    {line}")
        log.info(f"    standard checks: {lv.get('checks')}")


def night_span(cal: Calendar, night: str) -> tuple[datetime, datetime]:
    """(start, entries stop) in UTC for the night that starts on local date `night`."""
    from datetime import date  # noqa: PLC0415
    from datetime import datetime as dt  # noqa: PLC0415
    from zoneinfo import ZoneInfo  # noqa: PLC0415

    tz, d = ZoneInfo(cal.tz), date.fromisoformat(night)
    start = dt.combine(d, cal.start, tzinfo=tz).astimezone(UTC)
    stop = dt.combine(d + timedelta(days=1), cal.entries_stop, tzinfo=tz).astimezone(UTC)
    return start, stop


def replay_night(cfg: config.Config, con: sqlite3.Connection, night: str, equity: float,
                 jcon: sqlite3.Connection | None = None) -> list[tuple[datetime, Any, str]]:
    """Replay one night from the db (page 18): (t, Decision, regime) for every coin every replay.step_min. With
    `jcon`, the paper desk trades the BUYs (honest candle fills, the same exit ladder) and every vote, decision,
    order and position is written there. No network: fees come from config (replay.*_fee_pct)."""
    from agents.forecast import CoinSeries  # noqa: PLC0415
    from core.loop import write_decisions  # noqa: PLC0415
    from core.paper import PaperDesk, force_close  # noqa: PLC0415
    from core.replay import HistoricDesk, run_tick  # noqa: PLC0415

    clock, cal = LiveClock(), Calendar.from_config(cfg)
    start, stop = night_span(cal, night)
    fees = Fees(style=cfg.get("execution.order_style"), taker=cfg.get("replay.taker_fee_pct"),
                maker=cfg.get("replay.maker_fee_pct"), source="config (replay)")
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    chart_rules, flow_rules = ChartRules.from_config(cfg), FlowRules.from_config(cfg)
    news = Announcements(con, SentimentRules.from_config(cfg), cfg.get("desk.quote"))
    hd = HistoricDesk(con, cal, chart_rules, flow_rules, news, fees.pct, fees.style, equity,
                      timedelta(minutes=cfg.get("whales.max_age_min")),
                      timedelta(hours=cfg.get("debate.fake_break_window_h")), (start, stop))
    end = night_end(cal, night)
    paper = None
    if jcon is not None:
        paper = PaperDesk(jcon, con, ExitRules.from_config(cfg), night, equity, fees.maker, fees.taker,
                          cfg.get("risk.stop_atr_15m"), end + timedelta(minutes=10))
        hd.account = paper.account
        jcon.execute("INSERT INTO journal VALUES (?,?,?,?)", (night, db.iso(start), "start",
                                                               json.dumps({"equity": equity, "replay": True})))
    coins = [c for (c,) in con.execute("SELECT DISTINCT coin FROM candles WHERE tf='5m' AND ts>=? AND ts<?",
                                       (db.iso(start), db.iso(stop))).fetchall()]
    btc = CoinSeries.of("BTC", forecast_train.load_all(con, "BTC", start - timedelta(days=9), stop), stop, chart_rules)
    regime_at = forecast_train.RegimeAt(btc, RegimeRules.from_config(cfg), timedelta(minutes=15), {})
    desk = wire_agents(cfg, con, Bus(), clock, Feed(ex, con, Bus(), clock, FeedSettings.from_config(cfg), [],
                                                    data.TickGuard(1), data.Staleness(1, 1)))
    chief_rules = ChiefRules.from_config(cfg)
    chief = Chief(chief_rules, Weights(ROOT / "data" / "weights.json", chief_rules))
    judges = [j for j, _ in desk.judges]
    step, t, out = timedelta(minutes=cfg.get("replay.step_min")), start, []
    while t < stop:
        state = regime_at(t)
        reading = RegimeReading(state, ("replayed from BTC candles",))
        if paper:
            paper.step_to(t)
        got = [run_tick(hd, agents=desk.agents, judges=judges, chief=chief, coin=c, t=t, regime=reading)
               for c in coins]
        for d in got:
            if paper and d.action == "BUY":
                paper.enter(d, t)
        if jcon is not None:
            write_decisions(jcon, night, t, got, regime=state, config_hash=cfg.hash)
        out += [(t, d, state) for d in got]
        t += step
    if paper:
        while t <= end and paper.open:
            paper.step_to(t)
            t += step
        force_close(paper, t, "end of data")
    asyncio.run(ex.close())
    return out


def night_end(cal: Calendar, night: str) -> datetime:
    """UTC end of the night window that starts on local date `night`."""
    from datetime import date  # noqa: PLC0415
    from zoneinfo import ZoneInfo  # noqa: PLC0415

    d = date.fromisoformat(night) + timedelta(days=1)
    return datetime.combine(d, cal.end, tzinfo=ZoneInfo(cal.tz)).astimezone(UTC)


def last_night(cal: Calendar, args: argparse.Namespace) -> str:
    return args.night or (to_local(cal.last_start(LiveClock().now()), cal.tz).date() - timedelta(days=1)).isoformat()


def run_replay(cfg: config.Config, args: argparse.Namespace) -> int:
    """make replay N=60: the last N nights through the full desk (page 18). Without --n: one night, every decision."""
    if args.n:
        return run_replay_n(cfg, args)
    con, cal = db.connect(args.db), Calendar.from_config(cfg)
    out = replay_night(cfg, con, last_night(cal, args), args.equity or 10_000)
    report_replay([(t, d) for t, d, _ in out], cal)
    return 0


def run_replay_n(cfg: config.Config, args: argparse.Namespace) -> int:
    from report import replay as rr  # noqa: PLC0415

    path = Path(args.config) if args.config else config.DEFAULT_PATH
    cfgx = config.load(path)
    cal = Calendar.from_config(cfgx)
    nights = rr.nights_back(last_night(cal, args), args.n)
    res = rr.full(cfgx, path, args.db, nights, ROOT / "replays", equity=args.equity or 10_000, procs=args.procs,
                  label=f"n{args.n}", today=today())
    for line in res.md:
        log.info(line)
    budget = cfgx.get("report.replay_total_max_min")
    log.info("REPLAY TIME", minutes=round(res.seconds / 60, 1), budget_min=budget, ok=res.seconds / 60 <= budget)
    if args.seasons:
        n0 = cfgx.get("report.season_block_nights")
        for k in range(cfgx.get("report.season_blocks")):
            block = rr.nights_back(last_night(cal, args), n0, skip=args.n + k * n0)
            got = rr.full(cfgx, path, args.db, block, ROOT / "replays", equity=args.equity or 10_000,
                          procs=args.procs, label=f"season{k + 1}", today=today())
            log.info(f"SEASON {k + 1}: {block[0]} .. {block[-1]}", **{"net R": got.summary.net_r,
                     "trades": got.summary.trades, "max DD %": got.summary.max_dd_pct, "not replayed":
                     len(got.failed)})
    return 0


def run_golive(cfg: config.Config, args: argparse.Namespace) -> int:
    """make golive (page 19): the go-live checklist with a status per line and the gates for the current stage. It
    changes nothing: no MODE, no stage, no level. LIVE is yours to type."""
    import subprocess  # noqa: PLC0415

    from core import golive as gl  # noqa: PLC0415

    now = LiveClock().now()
    st_path = ROOT / "data" / "desk_state.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {}
    stage, level = st.get("stage", "replay"), cfg.get("live.autonomy_level")
    con = db.connect(args.db)
    lines = golive_checklist(cfg, con, now)
    tested: dict[str, datetime | None] = {}
    for name, target in (("watchdog", "tests/test_watchdog.py"), ("kill switch", "tests/test_risk.py")):
        ok = subprocess.run([sys.executable, "-m", "pytest", "-q", target, "-k", "" if name == "watchdog" else
                             "kill"], cwd=ROOT, capture_output=True, check=False).returncode == 0
        tested[name] = now if ok else None
    net_r, max_dd, src = latest_replay(cfg)
    gate_rows = gl.gates(net_r=net_r, max_dd=max_dd, mismatches_n=gl.mismatches(ROOT / "data" / "logs"),
                         no_stop=gl.no_stop_orders(con), fill_gap_pct=None, tested=tested, now=now, cfg=cfg)
    log.info(f"STAGE {stage} (size x{gl.stage_mult(stage, cfg):g}) · autonomy level {level} · MODE "
             f"{config.env('MODE') or 'DRY'} · gates from {src}")
    log.info("GO-LIVE CHECKLIST (all must be YES)")
    for x in lines:
        log.info(x.text())
    log.info(f"GATES for {stage} (all must PASS)")
    for g in gate_rows:
        log.info(g.text())
    ready = all(x.ok for x in lines) and all(g.ok for g in gate_rows if g.ok is not None)
    log.info("VERDICT: " + ("every line YES and every gate PASS: you may type LIVE" if ready else
                            "NOT READY: stay DRY. Nothing was changed."))
    return 0


def golive_checklist(cfg: config.Config, con: sqlite3.Connection, now: datetime) -> list[Any]:
    from core import golive as gl  # noqa: PLC0415
    from web.app import Paths, create_app  # noqa: PLC0415

    has = {k: config.has_env(k) for k in gl.SECRET_KEYS}
    values = [config.env(k) for k in gl.SECRET_KEYS if has[k]]
    keys = gl.Line("Keys: trade ON, withdrawal OFF, IP whitelist ON", None if has["API_KEY"] else False,
                   "check on Coinbase (the desk can't see IP whitelists)" if has["API_KEY"] else
                   "no API keys in .env yet (you add them; never in chat)")
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from agents.whales import WhaleRules  # noqa: PLC0415
    body = TestClient(create_app(con_path(con), WhaleRules.from_config(cfg), LiveClock(),
                                 Paths(heartbeat=ROOT / "data" / "heartbeat.json"))).get("/state").text
    leaks = gl.secrets_in([*gl.log_texts(ROOT / "data" / "logs"), ("/state", body)], values)
    approved = ROOT / "data" / "approved_config_hash"
    want = approved.read_text().strip() if approved.exists() else ""
    gaps = gl.sleep_gaps(con, now - timedelta(days=1), timedelta(minutes=5))
    return [keys, gl.env_in_git(ROOT),
            gl.Line(".env values not in any log, not in /state", not leaks if values else None,
                    ("found in: " + ", ".join(leaks)) if leaks else ("none found" if values else
                                                                      "nothing to look for: .env has no secrets yet")),
            gl.Line("config.yaml hash matches the one you approved", bool(want) and want == cfg.hash,
                    f"running {cfg.hash}, approved {want or 'none recorded (write it to data/approved_config_hash)'}"),
            gl.Line("kill switch, /flat and watchdog tested on live small", None, "only possible on live small"),
            gl.Line("balance on the exchange equals the db", None if has["API_KEY"] else False,
                    "checked by reconcile every 2 min once keys are in" if has["API_KEY"] else "needs API keys"),
            gl.Line("Telegram pushes arrive on your phone", None if has["TELEGRAM_TOKEN"] else False,
                    "run make push-test and look at your phone" if has["TELEGRAM_TOKEN"] else
                    "no TELEGRAM_TOKEN in .env (revoke the one pasted in chat; make a new one)"),
            gl.Line("laptop doesn't sleep in the night window", not gaps,
                    "no gap over 5 min in the last 24 h of health rows" if not gaps else
                    "gaps: " + ", ".join(gaps[:4])),
            gl.Line("the time on your machine is synced", None, "checked against the exchange at every desk start "
                    "(max 1 s, refuses to start otherwise)")]


def con_path(con: sqlite3.Connection) -> str:
    return str(con.execute("PRAGMA database_list").fetchone()[2])


REPLAY_EQUITY = 10_000


def latest_replay(cfg: config.Config) -> tuple[float, float, str]:
    """Net R and max drawdown of the newest N-night replay with the running config."""
    from report import replay as rr  # noqa: PLC0415

    dbs = sorted((ROOT / "replays").glob(f"*-{cfg.hash}-n*.db"))
    if not dbs:
        old = sorted((ROOT / "replays").glob("*-n*.db"))
        return 0.0, 0.0, "no replay with this config yet (make replay N=60)" + (
            f"; newest is {old[-1].name}, an older config" if old else "")
    con = sqlite3.connect(dbs[-1])
    nights = [n for (n,) in con.execute("SELECT DISTINCT night FROM decisions ORDER BY night")]
    s = rr.summarize(con, nights, Calendar.from_config(cfg), equity=REPLAY_EQUITY,
                     over=cfg.get("chief.agent_over_score"), missed=lambda x: 0)[0]
    return s.net_r, s.max_dd_pct, f"{dbs[-1].name} ({len(nights)} nights, {s.trades} trades)"


def today() -> str:
    return to_local(LiveClock().now(), config.load().get("desk.timezone")).date().isoformat()


def run_compare(cfg: config.Config, args: argparse.Namespace) -> int:
    """Testing a rule change (page 18): config.yaml vs config.test.yaml on the same N nights, side by side. Tune on
    nights 1-40, judge on 41-60. You decide; nothing is ever merged by the desk."""
    from report import replay as rr  # noqa: PLC0415

    test_path = Path(args.config or ROOT / "config.test.yaml")
    base, test = config.load(config.DEFAULT_PATH), config.load(test_path)
    log_path = ROOT / "data" / "rule_changes.json"
    done = [datetime.fromisoformat(x) for x in json.loads(log_path.read_text())] if log_path.exists() else []
    refused = rr.week_changes_ok(done, LiveClock().now(), base)
    if refused:
        push.send("problem", f"rule change {refused}")
        log.error(refused)
        return 1
    nights = rr.nights_back(last_night(Calendar.from_config(base), args), args.n or base.get("report.replay_nights"))
    a = rr.full(base, config.DEFAULT_PATH, args.db, nights, ROOT / "replays", equity=args.equity or 10_000,
                procs=args.procs, label="base", today=today())
    b = rr.full(test, test_path, args.db, nights, ROOT / "replays", equity=args.equity or 10_000, procs=args.procs,
                label="test", today=today())
    for x, y in zip(rr.lines(a.check, title="config.yaml CHECK"), rr.lines(b.check, title="config.test.yaml CHECK"),
                    strict=True):
        log.info(f"{x:<70} | {y}")
    log.info(rr.verdict(a.check, b.check, base))
    for f in rr.overfit(a.check, b.check, base):
        log.warning(f)
    return 0


def run_review(cfg: config.Config, args: argparse.Namespace) -> int:
    """make review: replay last night on the paper desk, then the morning job exactly as 07:05 runs it (journal,
    scorecard, self-review, morning report). Candles come from the data db."""
    from agents.chart import load_bars  # noqa: PLC0415
    from report import morning  # noqa: PLC0415

    data_con, cal = db.connect(args.db), Calendar.from_config(cfg)
    night, equity = last_night(cal, args), args.equity or 10_000
    jcon = db.connect(args.journal_db or ":memory:")
    replay_night(cfg, data_con, night, equity, jcon)
    m = morning.run(jcon, lambda c, tf, a, b: load_bars(data_con, c, tf, a, b), night, cfg,
                    night_end(cal, night) + timedelta(minutes=5), out_dir=ROOT / cfg.get("journal.dir"),
                    weights=Weights(ROOT / "data" / "weights.json", ChiefRules.from_config(cfg)).live())
    log.info(f"NIGHT {night} (a replay, not a result)")
    for x in [*m.report, "", *m.numbers.lines(), "", *m.scorecard, "", *m.review]:
        log.info(x)
    log.info("files", paths=[str(f.relative_to(ROOT)) for f in m.files])
    return 0


def schedule_morning(cfg: config.Config, con: sqlite3.Connection, cal: Calendar) -> Any:
    """07:05 local: the morning job on the night that just ended; the push is the report link + 3 lines."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler  # noqa: PLC0415

    from agents.chart import load_bars  # noqa: PLC0415
    from report import morning  # noqa: PLC0415

    def job() -> None:
        now = LiveClock().now()
        night = cal.night_id(now - timedelta(minutes=30))
        if night is None:
            return
        try:
            m = morning.run(con, lambda c, tf, a, b: load_bars(con, c, tf, a, b), night, cfg, now,
                            out_dir=ROOT / cfg.get("journal.dir"),
                            weights=Weights(ROOT / "data" / "weights.json", ChiefRules.from_config(cfg)).live())
            link = f"http://127.0.0.1:{cfg.get('web.port')}/ · journal/{night}-morning.md"
            push.send("morning", morning.push_text(m.report, link))
        except Exception as err:  # noqa: BLE001 - never hide a skipped step
            push.send("problem", f"morning report failed: {type(err).__name__}: {err}")

    hour, minute = map(int, cfg.get("report.morning_at").split(":"))
    sched = AsyncIOScheduler(timezone=cfg.get("desk.timezone"))
    sched.add_job(job, "cron", hour=hour, minute=minute)
    sched.start()
    return sched


def run_exits(cfg: config.Config, args: argparse.Namespace) -> int:
    """Step 15 proof: real breakouts that held, replayed through the exit ladder on real 1m candles."""
    from agents.risk import RiskRules  # noqa: PLC0415
    from report.breakouts import graded_breaks  # noqa: PLC0415
    from report.exit_replay import replay_trade  # noqa: PLC0415

    con, cal = db.connect(args.db), Calendar.from_config(cfg)
    night = args.night or (to_local(LiveClock().now(), cal.tz).date() - timedelta(days=2)).isoformat()
    start, stop = night_span(cal, night)
    end = stop + timedelta(hours=1)                         # the 06:50 close always comes before this
    r, chart_rules = ExitRules.from_config(cfg), ChartRules.from_config(cfg)
    maker, taker = cfg.get("replay.maker_fee_pct"), cfg.get("replay.taker_fee_pct")
    usd, want = args.equity or cfg.get("replay.exit_trade_usd"), cfg.get("replay.exit_trades")
    log.info("EXIT REPLAY (a replay, not a result; entries forced at the breakout, the desk's vetoes not asked)",
             night=night, usd=usd, maker_pct=maker, taker_pct=taker)
    coins = [c for (c,) in con.execute("SELECT DISTINCT coin FROM candles WHERE tf='15m' AND ts>=? AND ts<?",
                                       (db.iso(start), db.iso(stop)))]
    shown = 0
    for coin in sorted(coins):
        for g in graded_breaks(con, coin, cal, chart_rules, since=start, now=end):
            if shown >= want or g.brk.outcome != "held" or not g.brk.decided or g.brk.decided >= stop:
                continue
            t = replay_trade(con, g.brk, r, usd=usd, maker_pct=maker, taker_pct=taker,
                             atr_n=RiskRules.from_config(cfg).atr_n, until=end, tz=cal.tz)
            if t is None:
                continue
            shown += 1
            held = to_local(g.brk.decided, cal.tz)
            log.info(f"TRADE {shown}: {coin} grade {g.grade}, 15m breakout candle {to_local(g.brk.ts, cal.tz):%H:%M}, "
                     f"held at {held:%H:%M} (times Los Angeles)")
            for line in t.lines:
                log.info(line)
            log.info("EXIT RECORD", **record(t.pos).__dict__)
    return 0


def report_replay(out: list[tuple[datetime, Any]], cal: Calendar) -> None:
    buys = [(t, d) for t, d in out if d.action == "BUY"]
    setups = [(t, d) for t, d in out if d.action != "BUY" and any(v.agent.startswith("04") and v.levels.get("grade")
                                                                   for v in d.votes)]
    stoppers: dict[str, int] = {}
    for _, d in out:
        if d.action == "SKIP":
            key = d.why.split(":")[0]
            stoppers[key] = stoppers.get(key, 0) + 1
    log.info("DECISIONS", total=len(out), buy=len(buys), watch=sum(d.action == "WATCH" for _, d in out),
             skip=sum(d.action == "SKIP" for _, d in out), skips_with_a_live_setup=len(setups))
    log.info("SKIPPED BY", **dict(sorted(stoppers.items(), key=lambda kv: -kv[1])))
    for t, d in buys + setups:
        log.info(f"[{to_local(t, cal.tz):%H:%M}] {chief_line(d)}")


def chief_line(d: Any) -> str:
    from agents.chief import chat_line  # noqa: PLC0415
    return chat_line(d)


def wire_exec(cfg: config.Config, con: sqlite3.Connection, desk: Desk, feed: Feed, clock: Any, *, equity: float
              ) -> Executor:
    """MODE=DRY: DryBroker on the live feed. LIVE needs the page 19 gates and keys (step 19); until then refused."""
    from exec.dry import DryBroker  # noqa: PLC0415

    mode = config.env("MODE")
    if mode != "DRY":
        raise SystemExit(f"MODE={mode}: only DRY is wired before the go-live checklist (step 19)")
    rules, cal = ExecRules.from_config(cfg), desk.cal

    def book(coin: str) -> Any:
        return desk.books.books.get(coin)

    broker = DryBroker(rules, book, clock.now, lambda: desk.fees.taker, lambda: desk.fees.maker, equity)

    def fills(coin: str, t: Mapping[str, Any]) -> None:
        broker.on_trade(coin, float(t["price"]), float(t["amount"]), clock.now())

    feed.trade_hooks.append(fills)
    ex = Executor(con, rules, broker, clock.now, lambda: cal.night_id(clock.now()) or "day", push.send,
                  lambda: broker.cash_usd + sum(q * (desk.tape.last_px.get(c) or 0) for c, q in broker.held.items()),
                  desk.tape.last_px.get, book, lambda c: Precision.load(con, c), mode, cfg.get("risk.stop_atr_15m"))
    if desk.kill is not None:
        desk.kill.broker = ex
    return ex


def wire_manage(cfg: config.Config, con: sqlite3.Connection, desk: Desk, ex: Executor, *,
                regime: Callable[[], str]) -> PositionManager:
    """Page 15: exits on closed 1m candles; signals = whale dump flag, regime flip to RISK-OFF (once per position).
    p_win under the exit line needs the forecaster on open coins: not wired live yet (OPEN_QUESTIONS p15)."""
    from agents.chart import load_bars  # noqa: PLC0415

    told: set[str] = set()

    def bars(coin: str, since: datetime, now: datetime) -> list[Any]:
        return load_bars(con, coin, "1m", since, now - timedelta(minutes=1) + timedelta(seconds=1))

    def signals(coin: str, now: datetime) -> list[str]:
        out = ["dump"] if desk.flags.take(coin) else []
        if regime() == "RISK-OFF" and coin not in told:
            told.add(coin)
            out.append("regime")
        elif regime() != "RISK-OFF":
            told.discard(coin)
        return out

    def lot(coin: str) -> float:
        p = Precision.load(con, coin)
        return p.qty_step if p else 0.0

    return PositionManager(con, ExitRules.from_config(cfg), ex.broker, ex.ids, ex.night,
                           desk.books.books.get, bars, signals, lambda: desk.fees.taker, ex.say, push.send,
                           HoldOver(), lot)


def run_web(cfg: config.Config, args: argparse.Namespace) -> int:
    """make web: the dashboard on 127.0.0.1 only. Phone: through your own tunnel, password WEB_PASSWORD in .env."""
    import uvicorn  # noqa: PLC0415

    from agents.whales import WhaleRules  # noqa: PLC0415
    from web.app import Paths, create_app  # noqa: PLC0415

    host = cfg.get("web.host")
    if host != "127.0.0.1":
        log.error("web.host must be 127.0.0.1 (page 17): refusing to listen anywhere else", host=host)
        return 1
    hb = ROOT / "data" / ("heartbeat.json" if not args.at else "no-heartbeat-in-a-replay.json")
    paths = Paths(candles_db=args.candles_db or None, heartbeat=hb,
                  log=None if args.at else ROOT / "data" / "logs" / "night.log", weights=ROOT / "data" / "weights.json",
                  mode=config.env("MODE") or "DRY",
                  password=config.env("WEB_PASSWORD") if config.has_env("WEB_PASSWORD") else "",
                  chart_hours=cfg.get("web.chart_hours"))
    clock: Any = LiveClock()
    if args.at:
        clock = FixedAt(datetime.fromisoformat(args.at))
    uvicorn.run(create_app(args.db, WhaleRules.from_config(cfg), clock, paths), host=host, port=cfg.get("web.port"),
                log_level="warning")
    return 0


async def run_push_test(cfg: config.Config, args: argparse.Namespace) -> int:
    """make push-test: one test push through your own bot (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in .env)."""
    import httpx  # noqa: PLC0415

    async with httpx.AsyncClient(timeout=20) as client:
        transport = push.transport_from_env(client)
        text = "Night Bot test push: the desk can reach you. DRY run, nothing traded."
        if transport is None:
            log.warning("TEST PUSH not sent (no token in .env); it would read", text=text)
            return 1
        ok = await transport(text, True)
        log.info("TEST PUSH", sent=ok)
        return 0 if ok else 1


@dataclass(frozen=True)
class FixedAt:
    """--at: the dashboard as it looked at that moment (a replayed night)."""

    at: datetime

    def now(self) -> datetime:
        return self.at


@dataclass(frozen=True)
class Control:
    executor: Executor
    manager: PositionManager
    kill: Any
    state: Any
    regime: Callable[[], str]


def wire_telegram(cfg: config.Config, con: sqlite3.Connection, clock: Any, cal: Calendar, c: Control
                  ) -> list[Any]:
    """Pushes through the owner's own bot (or log lines without a token), the batch every few minutes, and the
    commands only the owner's chat id may send. Returns the coroutines to run with the desk."""
    from zoneinfo import ZoneInfo  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from core.control import DeskControl  # noqa: PLC0415

    client = httpx.AsyncClient(timeout=20)
    night = lambda: cal.night_id(clock.now()) or "day"  # noqa: E731
    pusher = push.Pusher(push.PushRules.from_config(cfg), push.transport_from_env(client), clock.now, night)
    push.install(pusher)

    def morning(now: datetime) -> datetime:
        start = to_local(cal.last_start(now), cal.tz)
        return datetime.combine(start.date() + timedelta(days=1), cal.end, tzinfo=ZoneInfo(cal.tz)).astimezone(UTC)

    ctl = DeskControl(con, c.state, c.executor, c.manager.hold, c.manager.rules, c.kill.fire, c.executor.equity,
                      c.regime, night, morning)

    async def batches() -> None:
        while True:
            await clock.sleep(cfg.get("push.batch_every_min") * 60)
            pusher.flush()

    out: list[Any] = [batches()]
    if config.has_env("TELEGRAM_TOKEN") and config.has_env("TELEGRAM_CHAT_ID"):
        cmds = push.Commands(config.env("TELEGRAM_CHAT_ID"), ctl, con, night, cfg.get("push.flat_sure_s"))
        reply = push.telegram(config.env("TELEGRAM_TOKEN"), config.env("TELEGRAM_CHAT_ID"), client)
        out.append(push.poll(config.env("TELEGRAM_TOKEN"), client, cmds, clock.now, lambda t: reply(t, False)))
    return out


async def reconcile_loop(ex: Executor, clock: Any, every_min: float) -> None:
    while True:
        await clock.sleep(every_min * 60)
        try:
            await ex.reconcile_once()
        except Exception as err:  # noqa: BLE001
            log.error("reconcile failed", error=f"{type(err).__name__}: {err}")


async def run_night(cfg: config.Config, args: argparse.Namespace) -> int:
    """make night: data feed + night loop, 24/7. Agents arrive in steps 5-13; until then nothing trades."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, bus, clock = db.connect(args.db), Bus(), LiveClock()
    try:
        await refresh_symbols(ex, con, cfg, ["BTC"])
        stale = data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min"))
        feed = Feed(ex, con, bus, clock, FeedSettings.from_config(cfg), ["BTC"],
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")), stale)
        scanner, regime = Scanner.from_config(ex, cfg), Regime(RegimeRules.from_config(cfg))
        every = timedelta(minutes=cfg.get("loop.regime_every_min"))
        comps = idle_components(args.equity, stale.is_stale)
        comps.scanner = lambda now: scanner.coins()
        last_regime = {"state": "NORMAL"}

        def read_regime(now: datetime) -> RegimeReading:
            got = regime.reading(con, now, every)
            last_regime["state"] = got.state
            return got

        comps.regime = read_regime
        cal = Calendar.from_config(cfg)
        desk = wire_agents(cfg, con, bus, clock, feed, equity=args.equity)
        comps.agents, comps.ctx_data, comps.on_dump = desk.agents, desk.ctx_data, desk.flags.raise_flag
        comps.judges = desk.judges
        ks, state = desk.kill, desk.state
        assert ks is not None and state is not None
        comps.flatten, comps.paused = ks.fire, state.paused
        chief_rules = ChiefRules.from_config(cfg)
        comps.chief = Chief(chief_rules, Weights(ROOT / "data" / "weights.json", chief_rules)).decide
        executor = wire_exec(cfg, con, desk, feed, clock, equity=args.equity)
        comps.enter, comps.equity = executor.enter, executor.equity
        executor.reentry = lambda coin, now: reentry_block(con, coin, now, timedelta(
            minutes=cfg.get("exits.reentry_after_stop_min")))
        manager = wire_manage(cfg, con, desk, executor, regime=lambda: last_regime["state"])
        comps.manage = manager.manage
        talk = wire_telegram(cfg, con, clock, cal, Control(executor, manager, ks, state, lambda: last_regime["state"]))
        comps.open_coins = lambda: [c for (c,) in con.execute("SELECT coin FROM positions WHERE closed IS NULL")]
        problems = await start_checks(ex, mode=executor.expected_mode, max_skew_s=executor.rules.max_skew_s,
                                      now=clock.now(), coins=["BTC"], precision=lambda c: Precision.load(con, c))
        if problems:
            log.error("start checks failed: refusing to start", problems=problems)
            return 1
        loop = NightLoop(clock, cal, LoopSettings.from_config(cfg), comps, con, bus, cfg,
                         ROOT / "data" / "heartbeat.json")
        comps.kill = lambda now: ks.check(now, comps.equity(), loop.st.equity_start if loop.st else comps.equity())
        schedule_maintenance(cfg, con)
        schedule_retrain(cfg, args.db, desk)
        schedule_morning(cfg, con, cal)
        log.info("desk up", mode=config.env("MODE"),
                 next_night=f"{to_local(cal.next_start(clock.now()), cal.tz):%Y-%m-%d %H:%M %Z}")
        await asyncio.gather(feed.run(None), loop.run(), follow_shortlist(scanner, feed, ex, con, cfg),
                             fee_loop(desk.fees, ex, clock), news_loop(desk.news, clock),
                             reconcile_loop(executor, clock, executor.rules.reconcile_min), *talk)
    finally:
        await ex.close()
    return 0


def main(argv: list[str]) -> int:
    """Entry point: python main.py <command>."""
    args = parse(argv)
    logs.setup(ROOT / "data" / "logs" / "night.log" if args.command == "night" else None)
    cfg = config.load()
    log.info("config loaded", config_hash=cfg.hash, path=str(cfg.path))
    if args.command == "hash":
        return 0
    if args.command in SYNC:
        return SYNC[args.command](cfg, args)
    if args.command in ASYNC:
        return int(asyncio.run(ASYNC[args.command](cfg, args)))
    step = NOT_BUILT.get(args.command)
    if step is None:
        log.error("unknown command", command=args.command)
        return 2
    log.warning("not built yet", command=args.command, step=step)
    return 3


SYNC: dict[str, Callable[[config.Config, argparse.Namespace], int]] = {
    "exits": run_exits, "web": run_web, "golive": run_golive, "replay": run_replay, "review": run_review,
    "compare": run_compare, "train": run_train, "model": lambda cfg, args: run_model(args)}
ASYNC: dict[str, Callable[[config.Config, argparse.Namespace], Any]] = {
    "data": run_data, "night": run_night, "push-test": run_push_test,
    "debate": run_debate, "sentiment": run_sentiment,
    "flow": run_flow, "chart": run_chart, "scan": run_scan, "whales": run_scan, "backfill": run_backfill}


if __name__ == "__main__":
    sys.exit(main(sys.argv))
