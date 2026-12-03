"""Page 19 going live: autonomy only the owner raises, stage sizes, the checklist never leaks a secret, gates."""

from __future__ import annotations

import ast
import asyncio
from datetime import timedelta
from pathlib import Path

from test_exec import decision, dry, executor

from conftest import T0
from core import db
from core import golive as gl
from core.config import Config
from exec import Executor

ROOT = Path(__file__).resolve().parent.parent


def test_autonomy_levels_follow_the_page(cfg: Config) -> None:
    assert "ideas only" in (gl.autonomy_refuses(0, 0, first_live_night=False, cfg=cfg) or "")
    assert "confirm" in (gl.autonomy_refuses(1, 0, first_live_night=False, cfg=cfg) or "")
    assert gl.autonomy_refuses(2, 1, first_live_night=False, cfg=cfg) is None
    assert "max 2" in (gl.autonomy_refuses(2, 2, first_live_night=False, cfg=cfg) or "")
    assert gl.autonomy_refuses(3, 5, first_live_night=False, cfg=cfg) is None
    assert "first live night" in (gl.autonomy_refuses(3, 2, first_live_night=True, cfg=cfg) or "")


def test_stage_sizes(cfg: Config) -> None:
    assert [gl.stage_mult(s, cfg) for s in ("replay", "dry", "live_small", "live_half", "live_full")] == \
        [0, 0, 0.25, 0.5, 1]


def test_entries_tonight_counts_filled_buys_from_the_db() -> None:
    con = db.connect(":memory:")
    for i, (side, filled) in enumerate((("buy", 1.0), ("buy", 0.0), ("sell", 1.0), ("buy", 2.0))):
        con.execute("INSERT INTO orders (id, coin, side, qty, filled, status, mode) VALUES (?,?,?,?,?,?,?)",
                    (f"n1130-XYZ-e-{i}", "XYZ", side, 1.0, filled, "filled", "LIVE"))
    assert gl.entries_tonight(con, "2026-11-30") == 2
    assert gl.entries_tonight(con, "2026-12-01") == 0


def test_executor_obeys_the_live_allow_hook(cfg: Config) -> None:
    con = db.connect(":memory:")
    allow = gl.live_allow(con, cfg, night=lambda: "2026-11-30", stage="live_small", level=0, first_live_night=True)
    ex: Executor = executor(cfg, dry(cfg), con, allow=allow)

    async def run() -> bool:
        return ex.enter(decision(), T0)

    assert asyncio.run(run()) is False
    stage0 = gl.live_allow(con, cfg, night=lambda: "2026-11-30", stage="dry", level=3, first_live_night=False)
    assert "size x0" in (stage0("XYZ", T0) or "")


def test_secret_check_never_returns_the_value() -> None:
    secret = "abcdef123456"
    found = gl.secrets_in([("desk.log", f"oops {secret}"), ("/state", "{}")], [secret, "x"])
    assert found == ["desk.log"]
    assert all(secret not in f for f in found)


def test_sleep_gaps_from_health_rows() -> None:
    con = db.connect(":memory:")
    for m in (0, 1, 2, 30, 31):
        db.insert_health(con, {"ts": T0 + timedelta(minutes=m), "ws_connected": 1, "tick_age_s": "{}",
                               "db_bytes": 0, "loop_lag_ms": 0.0, "cpu_pct": 0.0, "ram_mb": 0.0})
    gaps = gl.sleep_gaps(con, T0 - timedelta(hours=1), timedelta(minutes=5))
    assert len(gaps) == 1


def test_gates_fail_on_zero_r_and_stale_tests(cfg: Config) -> None:
    g = gl.gates(net_r=0.0, max_dd=0.0, mismatches_n=0, no_stop=[], fill_gap_pct=None,
                 tested={"watchdog": T0 - timedelta(days=8), "kill switch": T0}, now=T0, cfg=cfg)
    by = {x.name: x.ok for x in g}
    assert by["net R after fees above 0"] is False
    assert by["watchdog and kill switch tested this week"] is False
    assert by["dry fills within 0.1% of what the replay predicted"] is None


def test_the_desk_never_sets_live_or_raises_a_level() -> None:
    """No code writes .env, MODE, the stage or the autonomy level: only the owner does, by hand."""
    files = [*ROOT.glob("*.py"), *ROOT.glob("*/*.py")]
    files = [f for f in files if ".venv" not in f.parts and f.parent.name != "tests"]
    for f in files:
        text = f.read_text()
        for bad in ('environ["MODE"] =', "environ['MODE'] =", "putenv(", "set_key(", "desk_state.json\").write",
                    '"autonomy_level"] =', '"stage"] ='):
            assert bad not in text, f"{f.name} contains {bad!r}"
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("write_text", "open"):
                assert ".env" not in ast.unparse(node), f"{f.name} writes .env"
