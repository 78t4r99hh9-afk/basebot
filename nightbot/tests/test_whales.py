"""Page 6 Whale Watch: tape events, clusters, dedupe, the buy signal, dumps, the map."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.base import Ctx
from agents.whales import (
    HourVolume,
    WalletMemory,
    WhaleEvent,
    WhaleRules,
    WhaleTape,
    WhaleWatch,
    db_sink,
    load_events,
    make_tape,
    whale_map,
    whale_score,
)
from conftest import T0, load_fixture
from core import db
from core.bus import Bus
from core.clock import ReplayClock, from_ms
from core.config import Config
from core.loop import LoopSettings, NightLoop, idle_components
from core.night import Calendar
from manage.positions import ExitFlags
from web.app import create_app

MS = 1000


def rules(cfg: Config) -> WhaleRules:
    return WhaleRules.from_config(cfg)


def tape(cfg: Config, vol: float = 5e6) -> WhaleTape:
    return WhaleTape(rules(cfg), lambda coin: vol)


def trade(i: int, s: float, side: str, usd: float, px: float = 100.0) -> dict[str, Any]:
    return {"id": str(i), "timestamp": int((T0 + timedelta(seconds=s)).timestamp() * MS), "side": side,
            "price": px, "amount": usd / px}


def replay(cfg: Config) -> tuple[WhaleTape, float, str]:
    fx = load_fixture("tape_sol_whales.json")
    t = tape(cfg, fx["vol_usd_1h"])
    for tr in fx["trades"]:
        t.read(fx["coin"], tr)
    now = from_ms(fx["trades"][-1]["timestamp"])
    v = WhaleWatch(t.rules).run(Ctx("SOL", now, {"whales": list(t.events["SOL"]), "price": t.last_px["SOL"]}))
    return t, v.score, v.reasons[0]


def test_replayed_tape_gives_the_same_score_every_run(cfg: Config) -> None:
    runs = [replay(cfg) for _ in range(3)]
    assert len({(s, line) for _, s, line in runs}) == 1
    t, score, line = runs[0]
    kinds = [(e.kind, e.side) for e in t.events["SOL"]]
    assert kinds == [("tape", "buy"), ("cluster", "buy"), ("tape", "buy"), ("tape", "buy")]
    cluster = t.events["SOL"][1].usd
    assert 64_000 <= cluster < 75_000                       # 4 x $16k plus the small buys inside the 30 s
    assert score == pytest.approx(0.45 * 1.0 + 0.30 * cluster / 240_000, abs=1e-4)
    assert score > cfg.get("chief.agent_over_score")
    assert line.startswith("4 buys $") and "sells $0k" in line


def test_duplicate_trade_ids_are_counted_once(cfg: Config) -> None:
    t, con = tape(cfg), db.connect(":memory:")
    t.sinks.append(db_sink(con, "test"))
    whale = trade(1, 0, "buy", 50_000)
    assert len(t.read("SOL", whale)) == 1
    assert t.read("SOL", whale) == []                      # same id again: ignored by the tape
    db_sink(con, "test")(t.events["SOL"][0])               # and the db keeps one row even if it arrives twice
    assert con.execute("SELECT COUNT(*) FROM whales").fetchone()[0] == 1


def test_threshold_is_the_bigger_of_40k_and_half_a_percent_of_1h_volume(cfg: Config) -> None:
    assert tape(cfg, 1e6).threshold("X") == 40_000
    assert tape(cfg, 20e6).threshold("X") == 100_000
    assert tape(cfg, 20e6).read("X", trade(1, 0, "buy", 50_000)) == []


def test_cluster_needs_4_trades_in_30s_over_60k_and_never_reuses_trades(cfg: Config) -> None:
    t = tape(cfg)
    for i in range(3):
        assert t.read("A", trade(i, i, "buy", 25_000)) == []         # 3 trades, $75k: not enough trades
    ev = t.read("A", trade(3, 3, "buy", 25_000))
    assert [(e.kind, e.usd) for e in ev] == [("cluster", 100_000)]
    assert t.read("A", trade(4, 4, "buy", 25_000)) == []            # used trades are gone
    slow = tape(cfg)
    for i in range(4):
        assert slow.read("B", trade(i, i * 11, "buy", 20_000)) == []   # spread over 33 s


def test_one_whale_alone_never_says_yes(cfg: Config) -> None:
    t = tape(cfg)
    t.read("A", trade(1, 0, "buy", 500_000))
    score, veto, line = whale_score(list(t.events["A"]), T0 + timedelta(minutes=1), 100.0, rules(cfg), WalletMemory())
    assert score <= cfg.get("chief.agent_over_score") and not veto and "no signal" in line


def three_buys(t: WhaleTape, px_last: float = 100.0) -> None:
    for i, s in enumerate((0, 60, 120)):
        t.read("A", trade(i, s, "buy", 60_000, 100.0 if i < 2 else px_last))


def test_tape_whales_alone_top_out_under_the_bar_without_a_chain_feed(cfg: Config) -> None:
    """FROM THE PAGES weights: buy_ratio 0.45 is the most whale buys can give with no cluster and no chain data."""
    t = tape(cfg)
    three_buys(t)
    score, _, line = whale_score(list(t.events["A"]), T0 + timedelta(minutes=3), 100.0, rules(cfg), WalletMemory())
    assert score == pytest.approx(0.45) and "no signal" not in line


def test_buy_signal_needs_2x_sells_and_a_small_move(cfg: Config) -> None:
    r, now = rules(cfg), T0 + timedelta(minutes=3)
    t = tape(cfg)
    three_buys(t)
    for i in range(4):
        t.read("A", trade(20 + i, 130 + i, "buy", 20_000))           # + a $80k buy cluster
    assert whale_score(list(t.events["A"]), now, 102.0, r, WalletMemory())[0] > r.yes_bar
    assert "moved" in whale_score(list(t.events["A"]), now, 104.5, r, WalletMemory())[2]
    t.read("A", trade(9, 150, "sell", 50_000))
    t.read("A", trade(10, 400, "sell", 50_000))
    t.read("A", trade(11, 410, "sell", 50_000))                      # $150k of sells, none over $80k: no dump
    score, veto, line = whale_score(list(t.events["A"]), now + timedelta(minutes=4), 100.0, r, WalletMemory())
    assert score <= r.yes_bar and not veto and "not 2x" in line


def test_old_whale_data_does_not_count(cfg: Config) -> None:
    t = tape(cfg)
    three_buys(t)
    score, _, line = whale_score(list(t.events["A"]), T0 + timedelta(minutes=16), 100.0, rules(cfg), WalletMemory())
    assert score == 0.0 and line.startswith("0 buys")


def test_dump_vetoes_and_fires_once(cfg: Config) -> None:
    fired: list[str] = []
    t = tape(cfg)
    t.on_dump = lambda coin, reason, now: fired.append(f"{coin} {reason}")
    t.read("A", trade(1, 0, "sell", 90_000))
    assert fired == []
    t.read("A", trade(2, 100, "sell", 120_000))
    t.read("A", trade(3, 110, "sell", 95_000))                       # still the same dump
    assert fired == ["A DUMP 2 sells $210k"]                         # once, at the second big sell
    v = WhaleWatch(t.rules).run(Ctx("A", T0 + timedelta(minutes=2), {"whales": list(t.events["A"]), "price": 99.0}))
    assert v.veto and v.side == "sell" and v.score == 0.0


def test_chain_only_signal_never_triggers_an_entry(cfg: Config) -> None:
    r = rules(cfg)
    ev = [WhaleEvent("A", T0, "buy", 2e6, "chain", 100.0, f"c{i}", "0xabc") for i in range(5)]
    score, veto, _ = whale_score(ev, T0 + timedelta(minutes=1), 100.0, r, WalletMemory({"0xabc"}))
    assert score <= r.yes_bar and not veto


def loop_with(cfg: Config, bus: Bus, flags: ExitFlags, start: Any, tmp: Path) -> tuple[NightLoop, ReplayClock]:
    clock = ReplayClock(start)
    comps = idle_components(0.0, lambda coin, now: False)
    comps.on_dump = flags.raise_flag
    return NightLoop(clock, Calendar.from_config(cfg), LoopSettings.from_config(cfg), comps,
                     db.connect(":memory:"), bus, cfg, tmp / "hb.json"), clock


@pytest.mark.parametrize("start", [T0 + timedelta(minutes=5), T0 + timedelta(hours=13)], ids=["night", "day"])
def test_dump_reaches_positions_within_one_loop(cfg: Config, tmp_path: Path, start: Any) -> None:
    bus, flags = Bus(), ExitFlags()
    loop, clock = loop_with(cfg, bus, flags, start, tmp_path)
    t = make_tape(cfg, db.connect(":memory:"), bus, clock)
    t.read("SOL", trade(1, 300, "sell", 100_000))
    t.read("SOL", trade(2, 301, "sell", 100_000))
    asyncio.run(loop.run(until=start + timedelta(seconds=loop.s.tick_s * cfg.get("whales.dump_to_positions_loops"))))
    assert [f.coin for f in flags.pending()] == ["SOL"]
    assert "DUMP 2 sells $200k" in flags.pending()[0].reason


def test_hour_volume_reads_closed_1m_candles(cfg: Config) -> None:
    con, clock = db.connect(":memory:"), ReplayClock(T0 + timedelta(seconds=30))
    db.upsert_candles(con, [{"coin": "A", "tf": "1m", "ts": T0 - timedelta(minutes=m), "o": 1, "h": 1, "l": 1,
                             "c": 10.0, "v": 100.0, "source": "x"} for m in range(0, 70)])
    assert HourVolume(con, clock, timedelta(minutes=60))("A") == 60 * 1000.0   # minutes -60..-1; the open one out


def test_map_and_endpoint(cfg: Config, tmp_path: Path) -> None:
    con, clock = db.connect(tmp_path / "n.db"), ReplayClock(T0 + timedelta(minutes=31))
    t = tape(cfg)
    t.sinks.append(db_sink(con, "test"))
    t.read("SOL", trade(1, 0, "buy", 400_000))                      # 31 min old: off the map
    t.read("SOL", trade(2, 120, "buy", 400_000))
    t.read("SOL", trade(3, 180, "sell", 100_000))
    bubbles = whale_map(load_events(con, "SOL", T0), clock.now(), rules(cfg))
    assert [(b["side"], b["size_px"]) for b in bubbles] == [("buy", 40), ("sell", 24)]   # sqrt(1/4) -> halfway
    body = TestClient(create_app(tmp_path / "n.db", rules(cfg), clock)).get("/whales/sol").json()
    assert body["coin"] == "SOL" and body["bubbles"] == bubbles


def test_old_db_gets_the_new_whale_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE whales (coin TEXT, ts TEXT, side TEXT, usd REAL, wallet TEXT, source TEXT, "
                "trade_id TEXT UNIQUE)")
    old.commit()
    old.close()
    cols = {r[1] for r in db.connect(path).execute("PRAGMA table_info(whales)")}
    assert {"kind", "px"} <= cols
