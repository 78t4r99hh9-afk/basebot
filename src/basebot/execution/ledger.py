"""SQLite paper ledger: cash, positions, fills, equity marks, risk state, audit log.

Every state change happens inside one transaction. Risk state (including the
latched drawdown halt) is persisted so a restart cannot clear a halt.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from basebot.types import Portfolio, RiskState

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS positions (
    token TEXT PRIMARY KEY,
    pool TEXT NOT NULL,
    qty REAL NOT NULL CHECK (qty > 0),
    cost_usd REAL NOT NULL CHECK (cost_usd >= 0),
    opened_at TEXT NOT NULL,
    last_mark_usd REAL,
    last_mark_at TEXT
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    token TEXT NOT NULL,
    pool TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    qty REAL NOT NULL CHECK (qty > 0),
    cash_delta_usd REAL NOT NULL,
    notional_usd REAL NOT NULL,
    realized_pnl_usd REAL,
    gas_usd REAL NOT NULL,
    fee_bps REAL NOT NULL,
    impact_bps REAL NOT NULL,
    tax_bps REAL NOT NULL,
    haircut_bps REAL NOT NULL,
    total_cost_bps REAL NOT NULL,
    out_sim REAL NOT NULL,
    out_credited REAL NOT NULL,
    block INTEGER NOT NULL,
    reason_code TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS equity (
    ts TEXT NOT NULL,
    equity_usd REAL NOT NULL,
    cash_usd REAL NOT NULL,
    exposure_usd REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""


class LedgerError(Exception):
    pass


class Position(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str
    pool: str
    qty: float
    cost_usd: float
    opened_at: datetime
    last_mark_usd: float | None
    last_mark_at: datetime | None


class FillRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    ts: datetime
    token: str
    pool: str
    side: str
    qty: float
    cash_delta_usd: float
    notional_usd: float
    realized_pnl_usd: float | None
    gas_usd: float
    fee_bps: float
    impact_bps: float
    tax_bps: float
    haircut_bps: float
    total_cost_bps: float
    out_sim: float
    out_credited: float
    block: int
    reason_code: str
    confidence: float


class Ledger:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    @classmethod
    def open(cls, path: Path | str, starting_cash_usd: float, now: datetime) -> Ledger:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        led = cls(conn)
        conn.executescript(_SCHEMA)
        with led._tx():
            v = led._meta("schema_version")
            if v is None:
                led._set_meta("schema_version", SCHEMA_VERSION)
                led._set_meta("cash_usd", repr(float(starting_cash_usd)))
                led._set_meta("created_at", now.isoformat())
                led._event(now, "ledger_created", {"starting_cash_usd": starting_cash_usd})
            elif v != SCHEMA_VERSION:
                raise LedgerError(f"ledger schema {v} != {SCHEMA_VERSION}")
        return led

    # ---- transactions and meta -------------------------------------------------------

    class _Tx:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def __enter__(self) -> None:
            self.conn.execute("BEGIN IMMEDIATE")

        def __exit__(self, exc_type: object, *_: object) -> None:
            self.conn.execute("ROLLBACK" if exc_type else "COMMIT")

    def _tx(self) -> Ledger._Tx:
        return Ledger._Tx(self.conn)

    def _meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _event(self, ts: datetime, kind: str, detail: Mapping[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO events(ts, kind, detail) VALUES(?, ?, ?)",
            (ts.isoformat(), kind, json.dumps(detail, default=str, sort_keys=True)),
        )

    # ---- reads ---------------------------------------------------------------------------

    def cash_usd(self) -> float:
        v = self._meta("cash_usd")
        if v is None:
            raise LedgerError("ledger not initialized")
        return float(v)

    def positions(self) -> dict[str, Position]:
        out: dict[str, Position] = {}
        for r in self.conn.execute("SELECT * FROM positions"):
            d = dict(r)
            d["opened_at"] = datetime.fromisoformat(d["opened_at"])
            d["last_mark_at"] = (
                datetime.fromisoformat(d["last_mark_at"]) if d["last_mark_at"] else None
            )
            out[d["token"]] = Position(**d)
        return out

    def fills(self) -> list[FillRecord]:
        cols = ", ".join(FillRecord.model_fields)
        return [
            FillRecord(**dict(r))
            for r in self.conn.execute(f"SELECT {cols} FROM fills ORDER BY id")
        ]

    def events(self, kind: str | None = None) -> list[tuple[str, str, dict[str, Any]]]:
        q = "SELECT ts, kind, detail FROM events"
        args: tuple[str, ...] = ()
        if kind:
            q, args = q + " WHERE kind=?", (kind,)
        rows = self.conn.execute(q + " ORDER BY id", args)
        return [(r["ts"], r["kind"], json.loads(r["detail"])) for r in rows]

    def equity_curve(self) -> list[tuple[str, float]]:
        rows = self.conn.execute("SELECT ts, equity_usd FROM equity ORDER BY rowid")
        return [(r["ts"], r["equity_usd"]) for r in rows]

    def portfolio(self, now: datetime, max_mark_age: timedelta) -> Portfolio:
        """Marked at the last known price per unit; stale or missing marks count as 0."""
        pos: dict[str, float] = {}
        for p in self.positions().values():
            fresh = p.last_mark_at is not None and now - p.last_mark_at <= max_mark_age
            value = p.qty * p.last_mark_usd if fresh and p.last_mark_usd else 0.0
            pos[p.token] = value
        exposure = {k: v for k, v in pos.items() if v > 0}
        return Portfolio(equity_usd=self.cash_usd() + sum(pos.values()), positions_usd=exposure)

    def held_tokens(self) -> set[str]:
        return set(self.positions())

    # ---- writes -------------------------------------------------------------------------

    def record_marks(self, prices_usd: Mapping[str, float], now: datetime) -> None:
        with self._tx():
            for token, px in prices_usd.items():
                if px > 0:
                    self.conn.execute(
                        "UPDATE positions SET last_mark_usd=?, last_mark_at=? WHERE token=?",
                        (px, now.isoformat(), token),
                    )

    def record_equity(self, p: Portfolio, now: datetime) -> None:
        with self._tx():
            self.conn.execute(
                "INSERT INTO equity(ts, equity_usd, cash_usd, exposure_usd) VALUES(?,?,?,?)",
                (now.isoformat(), p.equity_usd, self.cash_usd(), p.exposure_usd),
            )

    def apply_fill(self, f: FillRecord, mark_usd: float) -> None:
        """Atomically: cash, position and fill row. Raises (and rolls back) on violation."""
        with self._tx():
            cash = self.cash_usd() + f.cash_delta_usd
            if cash < 0:
                raise LedgerError("fill would make cash negative")
            pos = self.positions().get(f.token)
            realized: float | None = None
            if f.side == "buy":
                if pos is None:
                    self.conn.execute(
                        "INSERT INTO positions(token, pool, qty, cost_usd, opened_at, "
                        "last_mark_usd, last_mark_at) VALUES(?,?,?,?,?,?,?)",
                        (
                            f.token,
                            f.pool,
                            f.qty,
                            -f.cash_delta_usd,
                            f.ts.isoformat(),
                            mark_usd,
                            f.ts.isoformat(),
                        ),
                    )
                else:
                    self.conn.execute(
                        "UPDATE positions SET qty=qty+?, cost_usd=cost_usd+?, "
                        "last_mark_usd=?, last_mark_at=? WHERE token=?",
                        (f.qty, -f.cash_delta_usd, mark_usd, f.ts.isoformat(), f.token),
                    )
            else:
                if pos is None or f.qty > pos.qty:
                    raise LedgerError("sell exceeds position")
                frac = f.qty / pos.qty
                cost_out = pos.cost_usd * frac
                realized = f.cash_delta_usd - cost_out
                if f.qty == pos.qty:
                    self.conn.execute("DELETE FROM positions WHERE token=?", (f.token,))
                else:
                    self.conn.execute(
                        "UPDATE positions SET qty=qty-?, cost_usd=cost_usd-?, "
                        "last_mark_usd=?, last_mark_at=? WHERE token=?",
                        (f.qty, cost_out, mark_usd, f.ts.isoformat(), f.token),
                    )
            self._set_meta("cash_usd", repr(cash))
            row = f.model_copy(update={"realized_pnl_usd": realized}).model_dump()
            row["ts"] = f.ts.isoformat()
            cols = list(row)
            self.conn.execute(
                f"INSERT INTO fills({', '.join(cols)}) VALUES({', '.join('?' * len(cols))})",
                [row[c] for c in cols],
            )
            self._event(
                f.ts,
                "fill",
                {
                    "token": f.token,
                    "side": f.side,
                    "qty": f.qty,
                    "cash_delta_usd": f.cash_delta_usd,
                },
            )

    def log(self, now: datetime, kind: str, detail: Mapping[str, Any]) -> None:
        with self._tx():
            self._event(now, kind, detail)

    # ---- risk state persistence ----------------------------------------------------------

    def load_risk_state(self) -> RiskState | None:
        v = self._meta("risk_state")
        return None if v is None else RiskState.model_validate_json(v)

    def save_risk_state(self, s: RiskState, now: datetime) -> None:
        with self._tx():
            prev = self.load_risk_state()
            self._set_meta("risk_state", s.model_dump_json())
            if s.drawdown_halted and (prev is None or not prev.drawdown_halted):
                self._event(now, "drawdown_halt", {"peak": s.peak_equity_usd})
            if prev is not None and prev.drawdown_halted and not s.drawdown_halted:
                self._event(now, "drawdown_reset", {"by": s.drawdown_reset_by})

    def close(self) -> None:
        self.conn.close()
