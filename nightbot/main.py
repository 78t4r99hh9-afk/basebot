"""Starts the desk. On start it logs the config.yaml hash so every log knows which rules were live."""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
from pathlib import Path
from typing import Any

import structlog

from core import config, data, db, logs
from core.bus import Bus
from core.clock import LiveClock, to_local
from core.loop import LoopSettings, NightLoop, idle_components
from core.night import Calendar
from core.ws import Feed, FeedSettings

log = structlog.get_logger(agent="desk")
ROOT = Path(__file__).resolve().parent
NOT_BUILT = {"replay": 18, "web": 17, "review": 16, "model": 9}


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="main.py")
    p.add_argument("command", nargs="?", default="night")
    p.add_argument("--coins", default="", help="comma list, e.g. BTC,ETH (default: top N by volume)")
    p.add_argument("--top", type=int, default=5, help="how many coins when --coins is empty")
    p.add_argument("--minutes", type=float, default=10, help="data: how long to run")
    p.add_argument("--days", type=int, default=0, help="backfill: days (0 = config data.backfill_days)")
    p.add_argument("--db", default=str(ROOT / "data" / "night.db"))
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


async def run_night(cfg: config.Config, args: argparse.Namespace) -> int:
    """make night: data feed + night loop, 24/7. Agents arrive in steps 5-13; until then nothing trades."""
    ex = data.make_exchange(config.env("EXCHANGE"), cfg.get("data.backfill_max_rps"))
    con, bus, clock = db.connect(args.db), Bus(), LiveClock()
    try:
        coins = await pick_coins(ex, cfg, args.coins, cfg.get("scanner.shortlist_size"))
        await refresh_symbols(ex, con, cfg, coins)
        stale = data.Staleness(cfg.get("data.stale_gap_s"), cfg.get("data.stale_clean_min"))
        feed = Feed(ex, con, bus, clock, FeedSettings.from_config(cfg), coins,
                    data.TickGuard(cfg.get("data.bad_tick_jump_pct")), stale)
        cal = Calendar.from_config(cfg)
        loop = NightLoop(clock, cal, LoopSettings.from_config(cfg), idle_components(args.equity, stale.is_stale),
                         con, bus, cfg, ROOT / "data" / "heartbeat.json")
        schedule_maintenance(cfg, con)
        log.info("desk up", mode=config.env("MODE"), coins=coins,
                 next_night=f"{to_local(cal.next_start(clock.now()), cal.tz):%Y-%m-%d %H:%M %Z}")
        await asyncio.gather(feed.run(None), loop.run())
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
    if args.command == "data":
        return asyncio.run(run_data(cfg, args))
    if args.command == "night":
        return asyncio.run(run_night(cfg, args))
    if args.command == "backfill":
        return asyncio.run(run_backfill(cfg, args))
    step = NOT_BUILT.get(args.command)
    if step is None:
        log.error("unknown command", command=args.command)
        return 2
    log.warning("not built yet", command=args.command, step=step)
    return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv))
