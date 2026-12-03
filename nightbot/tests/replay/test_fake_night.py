"""Step 4: a fake 8-hour night in under 30 s. The log is left in tests/replay/out/ to read."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fake_night import run

OUT = Path(__file__).resolve().parent / "out"


def test_fake_night() -> None:
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*"):
        f.unlink()
    desk, pushes, seconds = run(OUT / "fake_night.log", OUT / "fake_night.db")
    log = (OUT / "fake_night.log").read_text()
    con = sqlite3.connect(OUT / "fake_night.db")
    summary = json.loads(con.execute("SELECT text FROM journal WHERE kind='summary'").fetchone()[0])

    assert seconds < 30
    assert summary["entries"] == 6                                  # max 6 entries per night
    assert "max 6 entries tonight" in log
    assert "3 losses in a row: pause 45 min" in log                 # OUTCOMES start with 3 losses
    assert summary["crashes"] == 1 and "exit" in {k for k, _ in pushes}
    assert summary["timeouts"] == 1 and "agent timeout" in log
    assert summary["interrupted"] is True and "night marked interrupted" in log
    assert summary["shrunk"] is True and "shortlist shrinks" in log
    assert "slowest agent last hour" in log
    assert "night summary" in log and "loop #" in log
    assert con.execute("SELECT COUNT(*) FROM decisions WHERE action='BUY'").fetchone()[0] == 6
    assert con.execute("SELECT COUNT(DISTINCT config_hash) FROM decisions").fetchone()[0] == 1
    assert desk.opened == {}                                         # nothing left open at 07:00
