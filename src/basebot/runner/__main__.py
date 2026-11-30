"""`python -m basebot.runner {run,status,kill,halt-entries,resume,nightly,reset-drawdown}`

run [--max-ticks N] [--no-nightly]   the 24/7 paper loop (Ctrl-C / SIGTERM stops cleanly)
status                               health file + ledger summary
kill --reason TEXT                   stop the loop at the next tick (no orders at all)
halt-entries --reason TEXT           block new entries; exits keep running
resume                               remove both switches
nightly                              run fetch -> fit -> review now, in the foreground
reset-drawdown --operator NAME       clear a latched drawdown halt (re-bases the peak)
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from types import FrameType

from basebot.clock import SystemClock
from basebot.config import (
    ConfigError,
    load_data_config,
    load_execution_config,
    load_risk_config,
    load_runner_config,
    load_strategy_config,
)
from basebot.data.http import HttpxTransport
from basebot.data.wiring import DataStack, build_stack
from basebot.execution.ledger import Ledger
from basebot.execution.wiring import build_trader
from basebot.risk import reset_drawdown_halt
from basebot.runner.loop import Runner
from basebot.runner.nightly import Nightly, default_steps
from basebot.runner.ops import HALT_ENTRIES, KILL, Alerts, Switches, setup_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basebot.runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--max-ticks", type=int)
    r.add_argument("--no-nightly", action="store_true")
    sub.add_parser("status")
    for name in ("kill", "halt-entries"):
        sub.add_parser(name).add_argument("--reason", required=True)
    sub.add_parser("resume")
    sub.add_parser("nightly")
    sub.add_parser("reset-drawdown").add_argument("--operator", required=True)
    args = ap.parse_args(argv)
    try:
        risk = load_risk_config("config/risk.yaml")
        data = load_data_config("config/data.yaml")
        ex = load_execution_config("config/execution.yaml")
        strat = load_strategy_config("config/strategy.yaml")
        cfg = load_runner_config("config/runner.yaml")
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    clock = SystemClock()
    switches = Switches(cfg)

    if args.cmd in ("kill", "halt-entries"):
        name = KILL if args.cmd == "kill" else HALT_ENTRIES
        print(f"set {switches.set(name, args.reason, clock.now())}")
        return 0
    if args.cmd == "resume":
        cleared = [n for n in (KILL, HALT_ENTRIES) if switches.clear(n)]
        print(f"cleared: {cleared or 'nothing'}")
        return 0
    if args.cmd == "status":
        hp = Path(cfg.health_file)
        print(hp.read_text() if hp.exists() else "no health file yet")
        lp = Path(ex.ledger.path)
        if lp.exists():
            led = Ledger.open(lp, risk.starting_equity_paper, clock.now())
            pf = led.portfolio(clock.now(), timedelta(minutes=risk.max_mark_age_minutes))
            print(
                json.dumps(
                    {
                        "cash_usd": led.cash_usd(),
                        "equity_usd": pf.equity_usd,
                        "positions": pf.positions_usd,
                        "fills": len(led.fills()),
                    },
                    indent=1,
                )
            )
        print(f"switches: kill={switches.killed()} entries_halted={switches.entries_halted()}")
        return 0

    setup_logging(Path(cfg.log_file))
    alerts = Alerts(cfg.alerts, clock.now)

    def make_stack() -> DataStack:
        return build_stack(data, risk, HttpxTransport(data.http), clock, sleep=time.sleep)

    nightly = Nightly(
        cfg,
        clock,
        alerts,
        default_steps(risk, data, ex, strat, make_stack, clock),
        Path(cfg.control_dir) / "nightly_state.json",
    )
    if args.cmd == "nightly":
        print(json.dumps(nightly.run_once(), indent=1))
        return 0

    ledger = Ledger.open(ex.ledger.path, risk.starting_equity_paper, clock.now())
    if args.cmd == "reset-drawdown":
        st = ledger.load_risk_state()
        if st is None or not st.drawdown_halted:
            print("no drawdown halt is latched")
            return 0
        pf = ledger.portfolio(clock.now(), timedelta(minutes=risk.max_mark_age_minutes))
        ledger.save_risk_state(reset_drawdown_halt(st, pf.equity_usd, args.operator), clock.now())
        print(f"drawdown halt cleared by {args.operator}; new peak {pf.equity_usd:.2f}")
        return 0

    stack = make_stack()
    trader = build_trader(stack, risk, ex, ledger, clock)
    runner = Runner(
        risk=risk,
        data=data,
        ex=ex,
        strat=strat,
        cfg=cfg,
        stack=stack,
        trader=trader,
        clock=clock,
        switches=switches,
        alerts=alerts,
    )

    def on_signal(signum: int, frame: FrameType | None) -> None:
        runner.stop()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    stop_safety = threading.Event()

    def safety_loop() -> None:
        while not stop_safety.wait(cfg.tick_seconds):
            try:
                runner.refresh_safety()
            except Exception:  # background helper; failures show up as unscreened tokens
                import logging

                logging.getLogger("basebot").exception("safety refresh failed")

    threading.Thread(target=safety_loop, name="safety", daemon=True).start()
    hook = None if args.no_nightly else nightly.maybe_start
    n = runner.run(max_ticks=args.max_ticks, after_tick=hook)
    stop_safety.set()
    stack.snapshots.close()
    print(f"stopped after {n} ticks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
