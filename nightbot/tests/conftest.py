"""Shared test helpers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from core import config

FIXTURES = Path(__file__).resolve().parent / "fixtures"
T0 = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)


@pytest.fixture
def cfg() -> config.Config:
    return config.load()


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


class FakeExchange:
    """Scripted stand-in for ccxt. Each script item is a value to return or an exception to raise."""

    def __init__(self, trades: Sequence[Any] = (), books: Sequence[Any] = (),
                 ohlcv: dict[str, list[list[float]]] | None = None,
                 tickers: dict[str, Any] | None = None) -> None:
        self.trades, self.books = list(trades), list(books)
        self.ohlcv = ohlcv or {}
        self.tickers = tickers or {}
        self.books_by_sym: dict[str, Any] = {}
        self.calls: list[str] = []

    async def fetch_tickers(self) -> Any:
        self.calls.append("fetch_tickers")
        return self.tickers

    async def watch_trades(self, sym: str) -> Any:
        return self._next(self.trades, f"watch_trades {sym}")

    async def watch_order_book(self, sym: str, limit: int) -> Any:
        return self._next(self.books, f"watch_order_book {sym}")

    async def fetch_order_book(self, sym: str, limit: int) -> Any:
        self.calls.append(f"fetch_order_book {sym}")
        return self.books_by_sym.get(sym, {"bids": [[99.9, 1000]], "asks": [[100.1, 1000]]})

    async def fetch_ohlcv(self, sym: str, tf: str, since: int | None = None, limit: int = 300) -> Any:
        self.calls.append(f"fetch_ohlcv {sym} {since}")
        rows = self.ohlcv.get(f"{sym} {tf}", self.ohlcv.get(sym, []))
        if since is None:
            return rows[-limit:]
        step = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000}[tf]
        return [r for r in rows if since <= r[0] < since + limit * step]

    def _next(self, script: list[Any], call: str) -> Any:
        self.calls.append(call)
        if not script:
            raise asyncio.CancelledError
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
