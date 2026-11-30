"""Watch-only agent (config.yaml section 9b). Runs 24/7, places NO orders, holds NO positions.

Every tick (30 s): read both price sources for every watched pool and apply the stale-data
rule; URGENT alert when a pool's data is paused, log the gap when it resumes.
Every bar (15 min, once the bar has closed): update price bars and on-chain liquidity, tag
each token, and work out what each strategy WOULD do and what the emergency brake WOULD
say. Logged to var/watch/*.jsonl and sent to Telegram, clearly marked "WATCH-ONLY".
Hourly: token filter. Daily 01:00 PT: look for new candidates. 08:00 PT: morning report.

Telegram: the bot token and chat id come from the environment (TELEGRAM_BOT_TOKEN,
TELEGRAM_CHAT_ID). They are never written to a file or a log. Without them, messages go to
the log only. Text from token names is data: it is sent as plain text, never as markup.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import yaml

from basebot.clock import Clock, SystemClock
from basebot.constants import (
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    TELEGRAM_TEXT_CHARS,
    TELEGRAM_TIMEOUT_SECONDS,
)
from basebot.data.models import PoolInfo
from basebot.reflex.bars import Bar
from basebot.regimes.backtest import STRATEGIES, Costs, _empty_run
from basebot.regimes.brake import PACIFIC, BrakeConfig, BrakeState, check_entry
from basebot.regimes.config import RegimeConfig, load_regime_config
from basebot.regimes.feed import BarHistory, FeedStatus, check_prices
from basebot.regimes.forward import forward_infos, forward_pools
from basebot.regimes.liquidity import LiquidityHistory
from basebot.regimes.strategies import Params
from basebot.regimes.strategies.slow_trend_daily import DailyConfig
from basebot.regimes.tagger import Tag, tag_series

log = logging.getLogger("basebot.watch")
VAR = Path("var/regimes")


# ---- settings ------------------------------------------------------------------------


@dataclass(frozen=True)
class WatchConfig:
    tick_seconds: int
    bar_delay_seconds: int
    filter_refresh_minutes: int
    rediscover_hm: tuple[int, int]
    morning_hm: tuple[int, int]
    cooldown_minutes: int
    log_dir: Path
    equity: float
    failed_ticks_alert: int
    report_max_signals: int
    discovery_pages: int
    history_pages: int

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> WatchConfig:
        raw = yaml.safe_load(Path(path).read_text())
        w = raw["watch_only"]
        if w.get("enabled") is not True:
            raise SystemExit("watch_only.enabled is not true in config.yaml")

        def hm(text: str) -> tuple[int, int]:
            h, m = str(text).split()[0].split(":")
            return int(h), int(m)

        return cls(
            tick_seconds=int(w["tick_seconds"]),
            bar_delay_seconds=int(w["bar_delay_seconds"]),
            filter_refresh_minutes=int(w["filter_refresh_minutes"]),
            rediscover_hm=hm(w["rediscover_time"]),
            morning_hm=hm(raw["timing"]["morning_report"]),
            cooldown_minutes=int(w["alert_cooldown_minutes"]),
            log_dir=Path(w["log_dir"]),
            equity=float(raw["money"]["paper_starting_capital_usd"]),
            failed_ticks_alert=int(w["alert_after_failed_ticks"]),
            report_max_signals=int(w["report_max_signals"]),
            discovery_pages=int(w["discovery_pages"]),
            history_pages=int(w["history_pages"]),
        )


# ---- Telegram ------------------------------------------------------------------------


class Telegram:
    def __init__(
        self,
        token: str | None,
        chat_id: str | None,
        post: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self._token, self._chat = token, chat_id
        self._post = post or (
            lambda url, body: httpx.post(url, json=body, timeout=TELEGRAM_TIMEOUT_SECONDS)
        )

    @classmethod
    def from_env(cls) -> Telegram:
        return cls(os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID"))

    @property
    def configured(self) -> bool:
        return bool(self._token and self._chat)

    def send(self, text: str) -> bool:
        """Plain text only (no Markdown/HTML parsing). Never raises, never logs the token."""
        log.info("TELEGRAM %s", text.replace("\n", " | "))
        if not self.configured:
            return False
        try:
            r = self._post(
                f"https://api.telegram.org/bot{self._token}/sendMessage",
                {
                    "chat_id": self._chat,
                    "text": text[:TELEGRAM_TEXT_CHARS],
                    "disable_web_page_preview": True,
                },
            )
            ok = getattr(r, "is_success", True)
            if not ok:
                log.warning("telegram send failed: HTTP %s", getattr(r, "status_code", "?"))
            return bool(ok)
        except Exception as e:  # network trouble must never stop the watcher
            log.warning("telegram send failed: %s", type(e).__name__)
            return False


# ---- state ---------------------------------------------------------------------------


@dataclass
class PoolWatch:
    pool: str
    token: str
    symbol: str
    info: PoolInfo
    passes_filter: bool = False
    filter_reasons: tuple[str, ...] = ()
    main_seen: datetime | None = None
    backup_seen: datetime | None = None
    paused_since: datetime | None = None
    last_tag: Tag | None = None


@dataclass
class Signal:
    at: str
    symbol: str
    strategy: str
    regime: str
    reason: str
    entry_ref: float
    stop: float
    brake: list[str]

    def line(self) -> str:
        verdict = (
            "brake would ALLOW" if not self.brake else "brake would BLOCK: " + "; ".join(self.brake)
        )
        return (
            f"{self.symbol} {self.strategy}: {self.reason}. ref price {self.entry_ref:.6g}, "
            f"stop {self.stop:.6g} ({(1 - self.stop / self.entry_ref) * 100:.1f}% below). "
            f"{verdict}"
        )


@dataclass
class Watcher:
    cfg: WatchConfig
    rc: RegimeConfig
    brake_cfg: BrakeConfig
    params: Params
    costs: Costs
    stack: Any
    clock: Clock
    tg: Telegram
    refresh_universe: Callable[[], object]
    run_filter: Callable[[], object]
    # forward test: extra pools to keep updated, and a function giving its status text
    extra_pools: list[tuple[PoolInfo, str]] = field(default_factory=list)
    forward_text: Callable[[], str] | None = None
    pools: dict[str, PoolWatch] = field(default_factory=dict)
    last_bar: int = 0
    last_filter: datetime | None = None
    last_rediscover: date | None = None
    last_morning: date | None = None
    alerts_sent: dict[str, datetime] = field(default_factory=dict)
    signals: list[Signal] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    ticks: int = 0
    errors: int = 0

    # -- helpers --
    def _jsonl(self, name: str, obj: dict[str, Any]) -> None:
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.cfg.log_dir / name).open("a") as fh:
            fh.write(json.dumps(obj, default=str) + "\n")

    def alert(self, key: str, text: str, urgent: bool = False) -> None:
        now = self.clock.now()
        last = self.alerts_sent.get(key)
        if last and now - last < timedelta(minutes=self.cfg.cooldown_minutes):
            return
        self.alerts_sent[key] = now
        self._jsonl("alerts.jsonl", {"at": now, "key": key, "urgent": urgent, "text": text})
        self.tg.send(("URGENT " if urgent else "") + "[basebot WATCH-ONLY] " + text)

    def load_universe(self) -> None:
        uni = json.loads((VAR / "universe.json").read_text())
        filt = (
            json.loads((VAR / "filter.json").read_text()) if (VAR / "filter.json").exists() else {}
        )
        keep: dict[str, PoolWatch] = {}
        for c in uni:
            p = str(c["pool"])
            pw = self.pools.get(p) or PoolWatch(
                p, str(c["token"]), str(c["symbol"]), PoolInfo.model_validate(c["info"])
            )
            f = filt.get(p, {})
            pw.passes_filter = bool(f.get("passed"))
            pw.filter_reasons = tuple(f.get("reasons", ["not checked yet"]))
            keep[p] = pw
        self.pools = keep
        self.stack.snapshots.prepare(list(keep))

    # -- every tick --
    def check_feeds(self) -> None:
        now = self.clock.now()
        batch = self.stack.snapshots.build(list(self.pools))
        for p, pw in self.pools.items():
            s = batch.snapshots[p]
            if s.price_native_chain:
                pw.main_seen = now
            if s.price_native_dex:
                pw.backup_seen = now
            pc = check_prices(s, pw.main_seen, pw.backup_seen, now, self.rc)
            if pc.status is FeedStatus.PAUSE:
                if pw.paused_since is None:
                    pw.paused_since = now
                    self._jsonl(
                        "feed.jsonl",
                        {"at": now, "symbol": pw.symbol, "event": "pause", "reason": pc.reason},
                    )
                self.alert(
                    f"pause:{p}",
                    f"{pw.symbol}: data PAUSED. {pc.reason}. Entries would be blocked.",
                    urgent=True,
                )
            elif pw.paused_since is not None:
                gap = (now - pw.paused_since).total_seconds() / SECONDS_PER_MINUTE
                msg = f"{pw.symbol}: both price sources agree again after a {gap:.0f}-minute gap"
                self.gaps.append(msg)
                self._jsonl(
                    "feed.jsonl",
                    {"at": now, "symbol": pw.symbol, "event": "resume", "gap_minutes": gap},
                )
                self.alert(f"resume:{p}", msg)
                pw.paused_since = None

    def _pages(self, bh: BarHistory, pool: str) -> int:
        """One page normally; the full history if this pool's cache is short (e.g. the
        first download was interrupted by a restart)."""
        rows = bh.load_rows(pool)
        span = (rows[-1][0] - rows[0][0]) if rows else 0
        return (
            1 if span >= self.rc.min_history_bars * self.rc.bar_seconds else self.cfg.history_pages
        )

    # -- every bar --
    def on_bar(self, bar_ts: int) -> None:
        now = self.clock.now()
        bh = BarHistory(self.stack.gecko, VAR / "bars", log=log.info)
        lh = LiquidityHistory(self.stack.rpc, VAR / "liquidity", log=log.info)
        p = self.rc.params
        extra = [(i, tok) for i, tok in self.extra_pools if i.pool not in self.pools]
        for info, tok in extra:  # forward-test tokens that left the watch list
            bh.update(info.pool, tok, self.rc.bar_minutes, self._pages(bh, info.pool))
        lh.update(
            [pw.info for pw in self.pools.values()] + [i for i, _ in extra],
            int(now.timestamp())
            - p.liquidity_window_hours * SECONDS_PER_HOUR
            - p.liquidity_max_age_minutes * SECONDS_PER_MINUTE,
            int(now.timestamp()),
            p.liquidity_sample_minutes * SECONDS_PER_MINUTE,
            p.liquidity_time_tolerance_minutes * SECONDS_PER_MINUTE,
        )
        st = BrakeState(peak_equity=self.cfg.equity)
        st.on_mark(bar_ts, self.cfg.equity, self.brake_cfg)
        for pw in self.pools.values():
            bh.update(pw.pool, pw.token, self.rc.bar_minutes, self._pages(bh, pw.pool))
            bars = [b for b in bh.bars(pw.pool, self.rc.bar_seconds) if b.ts < bar_ts]
            if not bars:
                continue
            # The bar opening now. Its prices are unknown and are never used (Gate 2 proof).
            bars.append(
                Bar(bar_ts, bars[-1].close, bars[-1].close, bars[-1].close, bars[-1].close, 0.0)
            )
            tags = tag_series(bars, lh.samples(pw.pool), self.rc)
            tag, i = tags[-1], len(bars) - 1
            prev = pw.last_tag
            pw.last_tag = tag
            self._jsonl(
                "regimes.jsonl",
                {
                    "at": now,
                    "bar_open": bar_ts,
                    "symbol": pw.symbol,
                    "regime": tag.regime,
                    "raw": tag.raw,
                    "reason": tag.reason,
                },
            )
            if prev is not None and prev.regime != tag.regime:
                self.alert(
                    f"regime:{pw.pool}:{tag.regime}",
                    f"{pw.symbol} regime {prev.regime} -> {tag.regime}. {tag.rule}",
                )
            fn = STRATEGIES.get(tag.regime)
            plan = fn(bars, tags, i, self.params) if fn else None
            if plan is None:
                continue
            ref = bars[-1].close
            liq = self.stack.snapshots.build([pw.pool]).snapshots[pw.pool].liquidity_usd or 0.0
            risk = self.cfg.equity * self.brake_cfg.risk_per_trade_pct / 100 * plan.risk_mult
            size = (
                min(
                    risk / ((ref - plan.stop) / ref),
                    self.cfg.equity * self.brake_cfg.max_position_pct / 100,
                )
                if ref > plan.stop
                else 0.0
            )
            cost = self.costs.side_pct(pw.info.fee_bps or 0.0, size, liq) if size else 0.0
            fails = check_entry(
                st,
                self.brake_cfg,
                bar_ts,
                0,
                plan.stop > 0,
                _empty_run(bars, i),
                pw.passes_filter,
                cost,
            )
            if pw.paused_since is not None:
                fails.append("price data paused")
            if ref <= plan.stop:
                fails.append("price already below the stop")
            sig = Signal(
                now.isoformat(),
                pw.symbol,
                plan.strategy,
                tag.regime.value,
                plan.reason,
                ref,
                plan.stop,
                fails,
            )
            self.signals.append(sig)
            self._jsonl("signals.jsonl", sig.__dict__)
            self.tg.send(
                "[basebot WATCH-ONLY, no trade] would-be signal: "
                + sig.line()
                + f"\nRegime reason: {tag.reason}"
            )

    # -- report --
    def morning_report(self, today: date) -> str:
        y0 = datetime.combine(today - timedelta(days=1), datetime.min.time(), PACIFIC)
        y1 = y0 + timedelta(days=1)
        ysig = [s for s in self.signals if y0 <= datetime.fromisoformat(s.at) < y1]
        lines = [
            f"basebot morning report {today.isoformat()} (WATCH-ONLY: no trades, no "
            "positions, no profit expected or implied)",
            "",
            "1. Regimes now:",
        ]
        for pw in sorted(self.pools.values(), key=lambda x: x.symbol):
            t = pw.last_tag
            status = (
                "" if pw.passes_filter else " [filtered out: " + "; ".join(pw.filter_reasons) + "]"
            )
            if t is None:
                lines.append(f"- {pw.symbol}: no tag yet{status}")
            else:
                lines.append(f"- {pw.symbol}: {t.regime.value} ({t.rule}){status}")
        lines += ["", f"2. Yesterday: 0 trades (watch-only). Would-be signals: {len(ysig)}"]
        lines += [f"- {s.line()}" for s in ysig[: self.cfg.report_max_signals]]
        if len(ysig) > self.cfg.report_max_signals:
            lines.append(
                f"- ... and {len(ysig) - self.cfg.report_max_signals} more "
                "in var/watch/signals.jsonl"
            )
        lines += [
            "",
            "3. Brake: no positions, so 0% used of the "
            f"{self.brake_cfg.max_daily_loss_pct:g}% daily cap and of the "
            f"{self.brake_cfg.max_drawdown_pct:g}% drawdown brake.",
        ]
        lines += ["", "4. Night-shift proposals: none (paused in watch-only mode)."]
        if self.forward_text is not None:
            try:
                lines += ["", "5. " + self.forward_text()]
            except Exception as e:  # never lose the report over the forward test
                lines += ["", f"5. Forward test status unavailable ({type(e).__name__})"]
        if self.gaps:
            lines += ["", "Data gaps since last report:"] + [f"- {g}" for g in self.gaps]
        return "\n".join(lines)

    # -- main step --
    def tick(self) -> None:
        now = self.clock.now()
        local = now.astimezone(PACIFIC)
        if (
            self.last_rediscover != local.date()
            and (local.hour, local.minute) >= self.cfg.rediscover_hm
        ):
            self.last_rediscover = local.date()
            if self.pools:  # the first run already loaded fresh data
                self.refresh_universe()
            self.run_filter()
            self.load_universe()
            self.last_filter = now
        if self.last_filter is None or now - self.last_filter >= timedelta(
            minutes=self.cfg.filter_refresh_minutes
        ):
            self.run_filter()
            self.load_universe()
            self.last_filter = now
        self.check_feeds()
        step = self.rc.bar_seconds
        ts = int(now.timestamp())
        bar_open = ts - ts % step
        if bar_open > self.last_bar and ts - bar_open >= self.cfg.bar_delay_seconds:
            self.on_bar(bar_open)
            self.last_bar = bar_open
        if self.last_morning != local.date() and (local.hour, local.minute) >= self.cfg.morning_hm:
            self.last_morning = local.date()
            self.tg.send(self.morning_report(local.date()))
            self.gaps.clear()
        self.ticks += 1
        (self.cfg.log_dir / "health.json").write_text(
            json.dumps(
                {
                    "at": now.isoformat(),
                    "ticks": self.ticks,
                    "errors": self.errors,
                    "pools": {
                        pw.symbol: {
                            "regime": pw.last_tag.regime if pw.last_tag else None,
                            "filter": pw.passes_filter,
                            "paused": pw.paused_since is not None,
                        }
                        for pw in self.pools.values()
                    },
                    "telegram": self.tg.configured,
                    "mode": "watch-only",
                },
                default=str,
                indent=1,
            )
        )


def forward_status_text(dc: DailyConfig, cfg: WatchConfig, ex: Any) -> str:
    from basebot.regimes.forward import status

    filt_path = VAR / "filter.json"
    filt = json.loads(filt_path.read_text()) if filt_path.exists() else {}
    st = status(
        dc,
        load_regime_config(),
        BrakeConfig.load(),
        Params.load(),
        Costs(ex.haircuts.mev_bps + ex.haircuts.latency_drift_bps, ex.gas.usd_per_swap),
        cfg.equity,
        int(time.time()),
        lambda p: bool(filt.get(p, {}).get("passed")),
    )
    return st.text()


def run(args: argparse.Namespace) -> int:
    from basebot.config import load_execution_config
    from basebot.regimes import __main__ as cli

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # httpx logs full request URLs at INFO; a Telegram URL contains the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    cfg = WatchConfig.load()
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    ex = load_execution_config("config/execution.yaml")
    stack, *_ = cli._stack()
    dc = DailyConfig.load()
    tg = Telegram.from_env()
    if not tg.configured:
        log.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set: messages go to the log only")
    if not (VAR / "universe.json").exists():
        tg.send(
            "[basebot WATCH-ONLY] first start: downloading about 6 months of price and "
            "liquidity history. This takes 30-60 minutes; the next message says 'started'."
        )
        cli.cmd_fetch(
            argparse.Namespace(top_pages=cfg.discovery_pages, max_pages=cfg.history_pages)
        )
    w = Watcher(
        cfg,
        load_regime_config(),
        BrakeConfig.load(),
        Params.load(),
        Costs(ex.haircuts.mev_bps + ex.haircuts.latency_drift_bps, ex.gas.usd_per_swap),
        stack,
        SystemClock(),
        tg,
        refresh_universe=lambda: cli.cmd_fetch(
            argparse.Namespace(top_pages=cfg.discovery_pages, max_pages=cfg.history_pages)
        ),
        run_filter=lambda: cli.cmd_filter(argparse.Namespace()),
        extra_pools=[
            (i, str(c["token"])) for i, c in zip(forward_infos(dc), forward_pools(dc), strict=True)
        ],
        forward_text=lambda: forward_status_text(dc, cfg, ex),
    )
    local = w.clock.now().astimezone(PACIFIC)
    if (local.hour, local.minute) >= cfg.morning_hm:
        w.last_morning = local.date()  # started after 08:00: no duplicate report today
    w.tg.send("[basebot WATCH-ONLY] started. No orders, no positions. Watching for regimes.")
    n = 0
    while args.max_ticks is None or n < args.max_ticks:
        t0 = time.monotonic()
        try:
            w.tick()
            w.errors = 0
        except Exception as e:  # keep watching; alert after repeated failures
            w.errors += 1
            log.exception("tick failed")
            if w.errors >= cfg.failed_ticks_alert:
                w.alert(
                    "tick_errors",
                    f"{w.errors} ticks in a row failed: {type(e).__name__}",
                    urgent=True,
                )
        n += 1
        if args.max_ticks is None or n < args.max_ticks:
            time.sleep(max(0.0, cfg.tick_seconds - (time.monotonic() - t0)))
    return 0
