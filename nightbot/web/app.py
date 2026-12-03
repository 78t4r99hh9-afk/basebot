"""The dashboard (page 17): FastAPI on 127.0.0.1 only. One dark page that refreshes from /state every 2 s. No button
on it can trade: the page only looks. Phone access only through the owner's own tunnel, with the password in .env
(WEB_PASSWORD); the password is never logged or sent back."""

from __future__ import annotations

import base64
import hmac
import json
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse

from agents.chart import load_bars
from agents.whales import WhaleRules, load_events, whale_map
from core.clock import Clock
from web import chart_card
from web.state import state

STATIC = Path(__file__).resolve().parent / "static"


def read_only(path: Path | str) -> sqlite3.Connection:
    """The dashboard only reads: a fresh read-only connection per request, never the desk's own."""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


@dataclass(frozen=True)
class Paths:
    candles_db: Path | str | None = None          # default: the same db
    heartbeat: Path = Path("data/heartbeat.json")
    log: Path | None = None
    weights: Path | None = None
    mode: str = "DRY"
    password: str = ""                            # from .env; empty = no password (127.0.0.1 only)
    chart_hours: float = 8
    extra: dict[str, Any] = field(default_factory=dict)


def coin_ok(coin: str) -> str:
    coin = coin.upper()
    if not coin.isalnum() or len(coin) > 20:
        raise HTTPException(status_code=400, detail="bad coin")
    return coin


def weights_of(path: Path | None) -> dict[str, float]:
    try:
        live = json.loads(path.read_text()).get("live", {}) if path else {}
    except (OSError, ValueError):
        return {}
    return {str(k): float(v) for k, v in live.items()}


def create_app(db_path: Path | str, rules: WhaleRules, clock: Clock, paths: Paths | None = None) -> FastAPI:
    p = paths or Paths()
    app = FastAPI(title="Night Bot desk", docs_url=None, redoc_url=None, openapi_url=None)

    if p.password:
        @app.middleware("http")
        async def password(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            got = request.headers.get("authorization", "")
            want = "Basic " + base64.b64encode(f"owner:{p.password}".encode()).decode()
            if not hmac.compare_digest(got.encode(), want.encode()):
                return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="night bot"'})
            return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (STATIC / "index.html").read_text()

    @app.get("/state")
    def get_state(coin: str | None = None, since: str | None = None) -> dict[str, Any]:
        con = read_only(db_path)
        try:
            return state(con, now=clock.now(), coin=coin_ok(coin) if coin else None, since=since, mode=p.mode,
                         hb_path=p.heartbeat, log_path=p.log, weights=weights_of(p.weights), whale_rules=rules)
        finally:
            con.close()

    @app.get("/chart/{coin}")
    def chart(coin: str) -> Response:
        """15m candles with resistance, VWAP, magnet, the desk's entries and exits (B/S) and open stops."""
        return Response(chart_svg(db_path, p, coin_ok(coin), clock.now()), media_type="image/svg+xml")

    @app.get("/whales/{coin}")
    def whales(coin: str) -> dict[str, Any]:
        """Whale map for one coin: last 30 min, one bubble per event (green buy, red sell on the page)."""
        coin = coin_ok(coin)
        now = clock.now()
        con = read_only(db_path)
        try:
            events = load_events(con, coin, now - rules.map_window)
        finally:
            con.close()
        return {"coin": coin, "now": now.isoformat(), "bubbles": whale_map(events, now, rules)}

    return app


def chart_svg(db_path: Path | str, p: Paths, coin: str, now: datetime) -> str:
    con, cdb = read_only(db_path), read_only(p.candles_db or db_path)
    try:
        bars = load_bars(cdb, coin, "15m", now - timedelta(hours=p.chart_hours), now)
        row = con.execute("SELECT levels FROM votes WHERE coin=? AND agent LIKE '04%' AND levels IS NOT NULL "
                          "ORDER BY ts DESC LIMIT 1", (coin,)).fetchone()
        lv = json.loads(row[0]) if row else {}
        fills = [chart_card.Fill(datetime.fromisoformat(t), "B" if s == "buy" else "S", px) for t, s, px in con.execute(
            "SELECT ts, side, avg_px FROM orders WHERE coin=? AND filled>0 AND ts>=?",
            (coin, (now - timedelta(hours=p.chart_hours)).isoformat()))]
        stops = [s for (s,) in con.execute("SELECT stop FROM positions WHERE coin=? AND closed IS NULL", (coin,))]
    finally:
        con.close()
        cdb.close()
    mag = lv.get("magnet")
    return chart_card.svg(chart_card.Card(f"{coin} 15m", "resistance · VWAP · magnet · B/S fills · stops", bars,
                                          lv.get("resistance"), lv.get("vwap"), (mag, mag) if mag else None,
                                          fills=fills, stops=stops))
