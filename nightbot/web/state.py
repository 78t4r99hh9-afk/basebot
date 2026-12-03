"""What the dashboard shows (page 17): /state as one JSON, built from the db (read only), the heartbeat and the
log. Never a key, never a balance of the owner's other coins: only the desk's own rows."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.whales import WhaleRules, load_events, whale_map
from core import db, heartbeat
from report.journal import stopper

AGENTS = ("01 Scanner", "02 Regime", "03 Whale", "04 Chart", "05 Flow", "06 Forecast", "07 Sentiment", "08 Debate",
          "09 Risk", "10 Chief")


def rows(con: sqlite3.Connection, sql: str, *args: Any) -> list[dict[str, Any]]:
    cur = con.execute(sql, args)
    names = [c[0] for c in cur.description]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]


def current_night(con: sqlite3.Connection) -> str | None:
    got = con.execute("SELECT night FROM decisions ORDER BY ts DESC LIMIT 1").fetchone()
    return got[0] if got else None


def state(con: sqlite3.Connection, *, now: datetime, coin: str | None, since: str | None, mode: str,
          hb_path: Path, log_path: Path | None, weights: Mapping[str, float], whale_rules: WhaleRules
          ) -> dict[str, Any]:
    night = current_night(con) or ""
    start = con.execute("SELECT text FROM journal WHERE night=? AND kind='start' ORDER BY ts LIMIT 1",
                        (night,)).fetchone()
    eq0 = float(json.loads(start[0]).get("equity", 0)) if start else 0.0
    pnl = con.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM positions WHERE night=? AND closed IS NOT NULL",
                      (night,)).fetchone()[0]
    positions = rows(con, "SELECT id, coin, entry, qty, stop, opened, risk_usd FROM positions WHERE closed IS NULL "
                          "ORDER BY opened")
    equity = eq0 + float(pnl)
    open_risk = sum(float(p["risk_usd"] or 0) for p in positions)
    upto = db.iso(now)                                   # never show what happened after `now` (a replayed night)
    last_ts = con.execute("SELECT MAX(ts) FROM decisions WHERE night=? AND ts<=?", (night, upto)).fetchone()[0]
    shortlist = rows(con, "SELECT coin, action, ROUND(wscore, 2) AS score, why FROM decisions WHERE night=? AND ts=? "
                          "ORDER BY wscore DESC", night, last_ts)
    sel = (coin or (positions[0]["coin"] if positions else (shortlist[0]["coin"] if shortlist else ""))).upper()
    votes = rows(con, "SELECT agent, score, veto, reasons, levels, regime FROM votes WHERE night=? AND coin=? AND ts="
                      "(SELECT MAX(ts) FROM votes WHERE night=? AND coin=? AND ts<=?)", night, sel, night, sel, upto)
    regime = votes[0]["regime"] if votes else (con.execute("SELECT regime FROM votes WHERE night=? ORDER BY ts DESC "
                                                           "LIMIT 1", (night,)).fetchone() or [""])[0]
    last_votes = {v["agent"]: {"score": v["score"], "veto": bool(v["veto"]), "why": json.loads(v["reasons"])[0]
                               if v["reasons"] else "", "weight": weights.get(v["agent"][:2], 1.0)} for v in votes}
    risk: dict[str, Any] = next((json.loads(v["levels"]) for v in votes
                                 if v["agent"].startswith("09") and v["levels"]), {})
    age = heartbeat.age_s(hb_path, now)
    health = rows(con, "SELECT * FROM health ORDER BY ts DESC LIMIT 1")
    return {"now": now.isoformat(), "night": night, "equity": round(equity, 2), "night_pnl": round(float(pnl), 2),
            "open_risk": round(open_risk / equity * 100, 2) if equity else 0.0, "regime": regime, "mode": mode,
            "heartbeat_age": round(age, 1) if age is not None else None, "positions": positions,
            "shortlist": shortlist, "coin": sel, "last_votes": last_votes, "chat": chat(con, night, since, sel, upto),
            "whales": whale_map(load_events(con, sel, now - whale_rules.map_window), now, whale_rules) if sel else [],
            "risk_table": {"rows": risk.get("table", []), "formula": risk.get("formula", "")},
            "health": health[0] if health else {}, "log": log_tail(log_path, since)}


def chat(con: sqlite3.Connection, night: str, since: str | None, coin: str, upto: str) -> list[dict[str, Any]]:
    """Bull and Bear bubbles (the selected coin's last debate), Chief lines (BUY, WATCH, skips of a live setup), exits,
    newest first. Only what changed since `since` (data saver)."""
    after = since or ""
    out: list[dict[str, Any]] = []
    deb = rows(con, "SELECT ts, levels FROM votes WHERE night=? AND coin=? AND agent LIKE '08%' AND score>0 AND ts>? "
                    "AND ts<=? ORDER BY ts DESC LIMIT 1", night, coin, after, upto)
    for d in deb:
        lv = json.loads(d["levels"] or "{}")
        out += [{"ts": d["ts"], "who": "Bull", "text": x} for x in lv.get("bull", [])]
        out += [{"ts": d["ts"], "who": "Bear", "text": x} for x in lv.get("bear", [])]
    for d in rows(con, "SELECT d.ts, d.coin, d.action, d.wscore, d.why FROM decisions d WHERE d.night=? AND d.ts>? "
                       "AND d.ts<=? AND "
                       "(d.action!='SKIP' OR EXISTS (SELECT 1 FROM votes v WHERE v.night=d.night AND v.ts=d.ts AND "
                       "v.coin=d.coin AND v.agent LIKE '04%' AND v.levels LIKE '%\"grade\": \"%')) ORDER BY d.ts DESC "
                       "LIMIT 30", night, after, upto):
        by = f" ({stopper(d['why'])})" if d["action"] == "SKIP" else ""
        out.append({"ts": d["ts"], "who": "Chief", "text": f"{d['action']} {d['coin']} {d['wscore'] or 0:.2f}{by} | "
                                                           f"{d['why'][:120]}"})
    for e in rows(con, "SELECT ts, text FROM journal WHERE night=? AND kind='exit_record' AND ts>? AND ts<=? "
                       "ORDER BY ts DESC LIMIT 20", night, after, upto):
        r = json.loads(e["text"])
        out.append({"ts": e["ts"], "who": "Exit", "text": f"{r['coin']} {r['exits']} {r['pnl_usd']:+.2f} USD "
                                                          f"({r['pnl_r']:+.2f} R)", "usd": r["pnl_usd"]})
    return sorted(out, key=lambda x: x["ts"], reverse=True)[:60]


def log_tail(path: Path | None, since: str | None, n: int = 80) -> list[dict[str, str]]:
    """The live log, newest on top, with the agent for the color."""
    if path is None or not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 64_000))
        lines = f.read().decode("utf-8", "replace").splitlines()[1:]
    out = []
    for line in lines[-n:]:
        try:
            j = json.loads(line)
            item = {"ts": str(j.get("timestamp", "")), "agent": str(j.get("agent", "")),
                    "text": str(j.get("event", ""))[:200]}
        except ValueError:
            item = {"ts": line[:20], "agent": agent_of(line), "text": line[21:220]}
        if not since or item["ts"] > since:
            out.append(item)
    return out[::-1]


def agent_of(line: str) -> str:
    i = line.find("agent=")
    return line[i + 6:].split(maxsplit=1)[0].strip("'\"") if i >= 0 else ""
