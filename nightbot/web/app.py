"""Step 17: FastAPI dashboard on 127.0.0.1. Step 6 adds the whale map endpoint."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from agents.whales import WhaleRules, load_events, whale_map
from core.clock import Clock


def read_only(path: Path | str) -> sqlite3.Connection:
    """The dashboard only reads: a fresh read-only connection per request, never the desk's own."""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def create_app(db_path: Path | str, rules: WhaleRules, clock: Clock) -> FastAPI:
    app = FastAPI(title="Night Bot desk", docs_url=None, redoc_url=None)

    @app.get("/whales/{coin}")
    def whales(coin: str) -> dict[str, Any]:
        """Whale map for one coin: last 30 min, one bubble per event (green buy, red sell on the page)."""
        coin = coin.upper()
        if not coin.isalnum() or len(coin) > 20:
            raise HTTPException(status_code=400, detail="bad coin")
        now = clock.now()
        con = read_only(db_path)
        try:
            events = load_events(con, coin, now - rules.map_window)
        finally:
            con.close()
        return {"coin": coin, "now": now.isoformat(), "bubbles": whale_map(events, now, rules)}

    return app
