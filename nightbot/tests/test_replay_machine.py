"""Page 18: a replay of the same night twice gives identical results; the morning report and the replay report use
the same PnL function; a rule change on config.test.yaml never touches config.yaml; verdict, overfitting, the
weekly cap on rule changes."""

from __future__ import annotations

import hashlib
import random
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from core import config, db
from core.config import Config
from core.night import Calendar
from report import journal, morning, replay

NIGHT = "2026-11-28"
TF = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


def synthetic(path: Path) -> Path:
    """Ten days of seeded random-walk candles for BTC and XYZ, ending after the night."""
    con = db.connect(path)
    end = datetime(2026, 11, 29, 16, tzinfo=UTC)
    start = end - timedelta(days=10)
    rng = random.Random(18)
    for coin, px0 in (("BTC", 90_000.0), ("XYZ", 1.0)):
        px, m1 = px0, []
        t = start
        while t < end:
            o = px
            px *= 1 + rng.gauss(0, 0.0015)
            m1.append((t, o, max(o, px) * 1.0005, min(o, px) * 0.9995, px, rng.uniform(5, 50) * 1000 / px0))
            t += timedelta(minutes=1)
        for tf, n in TF.items():
            rows = []
            for k in range(0, len(m1) - n + 1, n):
                chunk = m1[k:k + n]
                rows.append((coin, tf, db.iso(chunk[0][0]), chunk[0][1], max(c[2] for c in chunk),
                             min(c[3] for c in chunk), chunk[-1][4], sum(c[5] for c in chunk), "synthetic"))
            con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return path


def dump(con: sqlite3.Connection) -> str:
    h = hashlib.sha256()
    for t in ("votes", "decisions", "orders", "positions"):
        for row in con.execute(f"SELECT * FROM {t} ORDER BY 1, 2, 3"):  # noqa: S608
            h.update(repr(row).encode())
    return h.hexdigest()


@pytest.fixture(scope="module")
def data_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synthetic(tmp_path_factory.mktemp("replay") / "data.db")


def test_the_same_night_twice_gives_identical_results(cfg: Config, data_db: Path) -> None:
    import main  # noqa: PLC0415

    hashes, counts = [], []
    for _ in range(2):
        data = sqlite3.connect(f"file:{data_db}?mode=ro", uri=True)
        j = db.connect(":memory:")
        out = main.replay_night(cfg, data, NIGHT, 10_000, j)
        counts.append(len(out))
        hashes.append(dump(j))
    assert counts[0] > 0 and counts == [counts[0]] * 2 and hashes[0] == hashes[1]


def test_a_rule_change_on_config_test_never_touches_config_yaml(data_db: Path, tmp_path: Path) -> None:
    before = config.DEFAULT_PATH.read_bytes()
    test = tmp_path / "config.test.yaml"
    test.write_text(before.decode().replace("  reentry_after_stop_min: 30", "  reentry_after_stop_min: 45"))
    cfg_test = config.load(test)
    assert cfg_test.hash != config.load().hash and cfg_test.get("exits.reentry_after_stop_min") == 45
    res = replay.full(cfg_test, test, str(data_db), [NIGHT], tmp_path / "replays", equity=10_000, procs=1,
                      label="test", today="2026-12-03")
    assert config.DEFAULT_PATH.read_bytes() == before
    hashes = {h for (h,) in sqlite3.connect(res.db_path).execute("SELECT DISTINCT config_hash FROM decisions")}
    assert hashes == {cfg_test.hash}
    assert (tmp_path / "replays" / f"{res.db_path.stem}.md").read_text().startswith("# Replay ")


def trade(coin: str, r: float, pnl: float, at: datetime) -> journal.Trade:
    return journal.Trade(f"{NIGHT}-{coin}", coin, at, at + timedelta(minutes=30), 1, 1, pnl, r, 1, 10, "trail",
                         "TREND", ("04 Chart",))


def test_morning_and_replay_report_use_the_same_pnl(cfg: Config) -> None:
    con = db.connect(":memory:")
    t0 = datetime(2026, 11, 29, 9, tzinfo=UTC)
    for k, (coin, entry, out) in enumerate((("XYZ", 100.0, 104.0), ("ABC", 50.0, 49.0))):
        oid = f"n1128-{coin}-e0-{k}"
        con.execute("INSERT INTO orders (id, ts, coin, side, qty, px, status, mode, filled, avg_px, fee_usd) "
                    "VALUES (?,?,?,'buy',10,?,'filled','REPLAY',10,?,0.5)", (oid, db.iso(t0), coin, entry, entry))
        con.execute("INSERT INTO orders (id, ts, coin, side, qty, px, status, mode, filled, avg_px, fee_usd) "
                    "VALUES (?,?,?,'sell',10,?,'filled','REPLAY',10,?,0.7)",
                    (f"x{k}", db.iso(t0 + timedelta(minutes=20)), coin, out, out))
        con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, closed, night, risk_usd) VALUES "
                    "(?,?,?,0,1,?,?,?,20)", (f"{NIGHT}-{coin}-{oid}", coin, entry, db.iso(t0),
                                             db.iso(t0 + timedelta(minutes=20)), NIGHT))
    ts = journal.trades(con, NIGHT, over=0.5)
    assert [t.pnl_usd for t in ts] == [38.8, -11.2]
    s, _, _ = replay.summarize(con, [NIGHT], Calendar.from_config(cfg), equity=10_000, over=0.5, missed=lambda x: 0)
    lines = morning.build(con, NIGHT, trades=ts, skips=[], miss=[], card={}, tip="no change.", tz="America/Los_Angeles")
    assert s.net_usd == 27.6 and lines[1] == "trades 2 · 1W 1L · +$27.60 · +1.4R"
    assert "net PnL after fees +$27.60" in "\n".join(replay.lines(s, title="ALL"))
    assert lines[3].startswith("worst ABC -0.56R") and lines[-1] == "suggest: none"


def summary(net_r: float, dd: float, regime: dict[str, float]) -> replay.Summary:
    return replay.Summary(60, 10, 5, 0, net_r, 0, dd, regime, {"Asia": net_r}, {}, 0, {}, 0)


def test_verdict_overfit_and_the_weekly_cap(cfg: Config) -> None:
    base = summary(2.0, 4.0, {"TREND": 2.0, "CHOP": 0.0})
    assert "WINS" in replay.verdict(base, summary(2.5, 4.3, {"TREND": 2.5, "CHOP": 0.0}), cfg)
    assert "over 10% worse" in replay.verdict(base, summary(2.5, 4.5, {}), cfg)
    assert "not better" in replay.verdict(base, summary(1.9, 3.0, {}), cfg)
    flags = replay.overfit(base, summary(2.5, 4.0, {"TREND": 2.5, "CHOP": -0.1}), cfg)
    assert flags == ["OVERFIT? it only helps in one regime: TREND"]
    now = datetime(2026, 12, 3, tzinfo=UTC)
    assert replay.week_changes_ok([now - timedelta(days=d) for d in (1, 2)], now, cfg) is None
    assert str(replay.week_changes_ok([now - timedelta(days=d) for d in (1, 2, 3)], now, cfg)).startswith("refused")
    assert replay.week_changes_ok([now - timedelta(days=d) for d in (1, 2, 8)], now, cfg) is None


def test_nights_back_and_the_tune_check_split() -> None:
    n = replay.nights_back("2026-12-01", 60)
    assert n[0] == "2026-10-03" and n[-1] == "2026-12-01" and len(n) == 60
    assert replay.split(n, [1, 40])[-1] == "2026-11-11" and replay.split(n, [41, 60])[0] == "2026-11-12"
    assert replay.nights_back("2026-12-01", 30, skip=60)[-1] == "2026-10-02"



def test_no_trades_for_three_nights_shows_who_vetoed_most() -> None:
    con = db.connect(":memory:")
    for i, night in enumerate(("2026-11-28", "2026-11-29", "2026-11-30")):
        t = datetime(2026, 11, 28, 9, tzinfo=UTC) + timedelta(days=i)
        con.execute("INSERT INTO decisions (night, ts, coin, action, wscore, why) VALUES (?,?,?,?,?,?)",
                    (night, db.iso(t), "XYZ", "SKIP", 0.4, "Risk veto: fees too big"))
    assert morning.no_trade_alarm(con, "2026-11-29", 3) is None              # only 2 nights so far
    line = morning.no_trade_alarm(con, "2026-11-30", 3)
    assert line is not None and line.startswith("no trades 3 nights: vetoed most") and "nothing loosened" in line
    con.execute("INSERT INTO positions (id, coin, entry, qty, stop, opened, night) VALUES ('p', 'XYZ', 1, 1, 0.9, "
                "'2026-11-30T09:00:00+00:00', '2026-11-30')")
    assert morning.no_trade_alarm(con, "2026-11-30", 3) is None
