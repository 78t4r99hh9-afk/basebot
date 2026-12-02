"""Page 3 storage: WAL, timezone on every timestamp, retention."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from conftest import T0
from core import db


def candle(minutes_ago: int, tf: str = "1m") -> dict[str, object]:
    return {"coin": "XYZ", "tf": tf, "ts": T0 - timedelta(minutes=minutes_ago), "o": 1, "h": 1, "l": 1,
            "c": 1, "v": 1, "source": "test"}


def test_wal_mode(tmp_path: Path) -> None:
    con = db.connect(tmp_path / "night.db")
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_naive_timestamp_never_enters_db() -> None:
    con = db.connect(":memory:")
    row = candle(0) | {"ts": datetime(2026, 12, 1, 7, 0)}  # noqa: DTZ001
    with pytest.raises(ValueError, match="without timezone"):
        db.upsert_candles(con, [row])
    assert db.counts(con)["candles"] == 0


def test_upsert_is_idempotent() -> None:
    con = db.connect(":memory:")
    db.upsert_candles(con, [candle(1), candle(2)])
    db.upsert_candles(con, [candle(1), candle(2)])
    assert db.counts(con)["candles"] == 2


def test_prune_keeps_windows_and_never_touches_votes() -> None:
    con = db.connect(":memory:")
    db.upsert_candles(con, [candle(31 * 1440), candle(29 * 1440), candle(181 * 1440, "5m"),
                            candle(179 * 1440, "5m"), candle(999 * 1440, "1h")])
    con.execute("INSERT INTO votes (night, ts, coin, agent, score) VALUES ('n', ?, 'XYZ', 'a', 1)",
                (db.iso(T0 - timedelta(days=999)),))
    assert db.prune(con, T0, {"1m": 30, "5m": 180}) == 2
    assert db.counts(con)["candles"] == 3
    assert db.counts(con)["votes"] == 1


def test_backfill_progress_roundtrip() -> None:
    con = db.connect(":memory:")
    assert db.backfill_done_until(con, "XYZ") is None
    db.backfill_mark(con, "XYZ", T0)
    assert db.backfill_done_until(con, "XYZ") == T0
