"""Page 17: a command from a strange chat id is ignored; /flat without "sure" does nothing; /state never contains a
key; quiet hours and the nightly cap; the page only looks; the password."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.whales import WhaleRules
from conftest import T0
from core import db
from core.clock import ReplayClock
from core.config import Config
from report import push
from web.app import Paths, create_app

NIGHT = "2026-11-30"


@dataclass
class FakeDesk:
    did: list[str] = field(default_factory=list)

    def status(self) -> str:
        self.did.append("status")
        return "equity $10,000.00"

    def why(self, coin: str) -> str:
        return f"why {coin}"

    def pause(self, now: datetime) -> str:
        self.did.append("pause")
        return "PAUSED"

    def resume(self) -> str:
        self.did.append("resume")
        return "resumed"

    async def flat(self, now: datetime) -> str:
        self.did.append("flat")
        return "FLAT"

    def skip(self, coin: str, now: datetime) -> str:
        self.did.append(f"skip {coin}")
        return "skipped"

    def hold(self, coin: str) -> str:
        return "held"


def commands(con: Any = None) -> tuple[push.Commands, FakeDesk]:
    d = FakeDesk()
    return push.Commands("42", d, con, lambda: NIGHT, 60), d


def test_a_command_from_a_strange_chat_id_is_ignored() -> None:
    c, d = commands()
    assert asyncio.run(c.handle("666", "/flat sure", T0)) is None
    assert asyncio.run(c.handle("666", "/pause", T0)) is None and d.did == []


def test_flat_without_sure_does_nothing() -> None:
    c, d = commands()
    assert str(asyncio.run(c.handle("42", "/flat sure", T0))).startswith("Sure?")  # no question was asked yet
    assert d.did == []
    assert str(asyncio.run(c.handle("42", "/flat", T0))).startswith("Sure?") and d.did == []
    late = T0 + timedelta(seconds=61)
    assert str(asyncio.run(c.handle("42", "/flat sure", late))).startswith("Sure?") and d.did == []
    assert asyncio.run(c.handle("42", "/flat sure", late + timedelta(seconds=5))) == "FLAT" and d.did == ["flat"]


def test_commands_are_journaled_with_what_they_changed() -> None:
    con = db.connect(":memory:")
    c, d = commands(con)
    asyncio.run(c.handle("42", "/skip sol", T0))
    asyncio.run(c.handle("42", "/pause", T0))
    rows = [json.loads(t) for (t,) in con.execute("SELECT text FROM journal WHERE kind='command'")]
    assert rows == [{"sent": "/skip sol", "did": "skipped"}, {"sent": "/pause", "did": "PAUSED"}]
    assert d.did == ["skip SOL", "pause"]


def pusher(cfg: Config, at: datetime) -> push.Pusher:
    return push.Pusher(push.PushRules.from_config(cfg), None, lambda: at, lambda: NIGHT)


def test_quiet_hours_only_entries_big_exits_limits_and_problems_sound(cfg: Config) -> None:
    p = pusher(cfg, T0 + timedelta(hours=3))                                 # 02:00 Los Angeles
    assert [p.send(k, "x", u) for k, u in (("entry", None), ("exit", 30.0), ("exit", 60.0), ("loss", -61.2),
                                            ("info", None), ("limit", None), ("problem", None))] == \
        ["loud", "silent", "loud", "loud", "silent", "loud", "loud"]
    assert p.morning() == ["x", "x"] and p.morning() == []
    day = pusher(cfg, T0 + timedelta(hours=1))                               # 00:00: not quiet yet
    assert day.send("exit", "x", 5.0) == "loud"


def test_max_12_a_night_then_one_batch_but_problems_still_go(cfg: Config) -> None:
    p = pusher(cfg, T0 + timedelta(hours=1))
    ways = [p.send("entry", f"BUY {k}") for k in range(14)]
    assert ways.count("loud") == 12 and ways[12:] == ["batch", "batch"]
    assert p.send("problem", "desk down") == "loud"
    assert p.flush() == 2 and p.outbox[-1] == ("2 more:\nBUY 12\nBUY 13", False) and p.flush() == 0


def test_page_formats() -> None:
    assert push.entry_text("XYZ", 760, 0.74, 4.1) == "BUY XYZ $760 · 0.74 · stop -4.1%"
    assert push.exit_text("XYZ", "TP1", 28.1, stop_to_entry=True) == "XYZ TP1 +$28.10 · stop → entry"
    assert push.loss_text("XYZ", -61.2, -0.77) == "XYZ stop -$61.20 (-0.77 R)"


def test_telegram_never_logs_the_token(capsys: pytest.CaptureFixture[str]) -> None:
    class Boom:
        async def post(self, url: str, **kw: Any) -> Any:
            raise RuntimeError(f"connect failed for {url}")

    send = push.telegram("123:SECRET-TOKEN", "42", Boom())
    assert asyncio.run(send("hi", True)) is False
    out = capsys.readouterr()
    assert "SECRET-TOKEN" not in out.out + out.err


def desk_db(tmp_path: Path) -> Path:
    path = tmp_path / "n.db"
    con = db.connect(path)
    con.execute("INSERT INTO journal VALUES (?,?,'start',?)", (NIGHT, db.iso(T0), json.dumps({"equity": 10_000})))
    con.execute("INSERT INTO votes (night, ts, coin, agent, score, veto, reasons, ms, regime, config_hash, levels) "
                "VALUES (?,?,'SOL','09 Risk',0,1,'[\"VETO\"]',1,'CHOP','h',?)",
                (NIGHT, db.iso(T0), json.dumps({"table": [{"item": "open risk", "now": "0%", "limit": "2%"}]})))
    con.execute("INSERT INTO decisions (night, ts, coin, action, wscore, why, size_usd, config_hash) VALUES "
                "(?,?,'SOL','SKIP',0.3,'Risk veto: x',0,'h')", (NIGHT, db.iso(T0)))
    con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, night, risk_usd, closed, pnl_usd) VALUES "
                "('a','SOL',100,1,97,?,?,30,?,28.1)", (db.iso(T0), NIGHT, db.iso(T0)))
    con.close()
    return path


SECRETS = {"API_KEY": "KEY-abc123", "API_SECRET": "SEC-def456", "TELEGRAM_TOKEN": "TOK-ghi789",
           "WEB_PASSWORD": "PW-jkl000"}


def test_state_never_contains_a_key(cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in SECRETS.items():
        monkeypatch.setenv(k, v)
    app = create_app(desk_db(tmp_path), WhaleRules.from_config(cfg), ReplayClock(T0 + timedelta(minutes=5)),
                     Paths(heartbeat=tmp_path / "hb.json"))
    client = TestClient(app)
    body = client.get("/state").text
    s = json.loads(body)
    assert not any(v in body for v in SECRETS.values())
    assert s["equity"] == 10_028.1 and s["night_pnl"] == 28.1 and s["regime"] == "CHOP" and s["coin"] == "SOL"
    assert set(s) >= {"equity", "night_pnl", "open_risk", "regime", "mode", "heartbeat_age", "positions", "shortlist",
                      "last_votes", "chat", "whales", "risk_table", "health"}
    assert s["risk_table"]["rows"][0]["item"] == "open risk" and s["heartbeat_age"] is None
    page = client.get("/").text
    assert "<form" not in page and "method=\"post\"" not in page.lower()               # the page only looks
    assert all(r.methods <= {"GET", "HEAD"} for r in app.routes if hasattr(r, "methods"))
    assert client.get("/chart/SOL").text.startswith("<svg")


def test_password_from_env_is_required_when_set(cfg: Config, tmp_path: Path) -> None:
    app = create_app(desk_db(tmp_path), WhaleRules.from_config(cfg), ReplayClock(T0),
                     Paths(heartbeat=tmp_path / "hb.json", password="pw"))
    client = TestClient(app)
    assert client.get("/state").status_code == 401
    ok = "Basic " + base64.b64encode(b"owner:pw").decode()
    assert client.get("/state", headers={"Authorization": ok}).status_code == 200
