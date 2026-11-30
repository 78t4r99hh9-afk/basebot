# basebot runbook (paper only)

There is no wallet, key or live order path in this build. Every "order" is a
paper fill in `var/paper.sqlite`.

## Start / stop
| What | Command |
|---|---|
| Run in the foreground | `.venv/bin/python -m basebot.runner run` |
| Run as a service | see `deploy/basebot.service` |
| Short smoke test | `.venv/bin/python -m basebot.runner run --max-ticks 3 --no-nightly` |
| Stop cleanly | Ctrl-C, or `systemctl stop basebot` (SIGTERM) |
| Status | `.venv/bin/python -m basebot.runner status` |

## Switches (files in `var/`, take effect at the next tick)
| Situation | Command | Effect |
|---|---|---|
| Something looks wrong, keep exits working | `runner halt-entries --reason "..."` | no new buys; stops/targets still exit |
| Stop everything now | `runner kill --reason "..."` | loop exits; no orders of any kind; service does not restart |
| Resume | `runner resume` | removes both switches (restart the service after a kill) |

## Halts (enforced by the risk layer, not the runner)
- **Daily loss** (`max_daily_loss_pct`): no entries until the next UTC day. Clears itself.
- **Drawdown** (`max_drawdown_pct`): latched; survives restarts. After you understand why:
  `runner reset-drawdown --operator YOUR_NAME` (re-bases the peak at current equity; logged).
- Exits are allowed during every halt.

## Alerts
Logged to `var/basebot.log` (lines starting `ALERT`). Set `BASEBOT_ALERT_WEBHOOK` to also
POST them as JSON (the host must be reachable from where the runner runs). Same alert at
most once per `alerts.cooldown_minutes`.

| Alert key | Meaning | What to do |
|---|---|---|
| `drawdown_halt` (critical) | drawdown halt latched | investigate, then `reset-drawdown` |
| `daily_halt` | daily loss limit hit | nothing; clears next UTC day |
| `blind:<token>` | open position without a fresh price; exits cannot run | check data sources; consider manual review |
| `data_errors` | N ticks in a row with source errors | check `health.json` errors, network, rate limits |
| `stale_data` | no complete snapshot for a while | same as above |
| `tick_exception` (critical) | a tick crashed (the loop continues) | read the traceback in the log |
| `calibration` (info) | calibration invalid; entries blocked | expected until a calibration passes its gate |
| `calibration_unreadable` | calibration file corrupt | rerun `research fit` |
| `nightly:<step>` | nightly fetch/fit/review failed | rerun `runner nightly` and read the log |

## Nightly job (in the runner, at `nightly_utc_hour`)
fetch history -> fit calibration -> brain review (`--dry-run` without `ANTHROPIC_API_KEY`).
Run it by hand: `runner nightly`. Results appear in `health.json` under `nightly` and in
`var/reports/`. Brain proposals are never applied automatically:
`brain list`, `brain show ID`, `brain apply ID --operator NAME` (then `research fit`).

## Health file (`var/health.json`)
Key fields: `latency_ms` (tick), `over_budget_ticks` (snapshots slower than the 500 ms
budget; entries skip those ticks, exits do not), `consecutive_errors`, `last_complete_at`,
`drawdown_halted`, `daily_halted`, `entries_halted_switch`, `calibration_problems`, `regimes`.

## Known limits
- Public endpoints: DexScreener ~350 ms per call and the public Base RPC (25 req/s, spiky)
  make the 500 ms snapshot budget tight; a paid RPC endpoint is the first upgrade.
- Live bars are built from snapshot prices every `tick_seconds`; volume per bar uses
  DexScreener's rolling 5-minute volume, which approximates GeckoTerminal's bar volume.
- Uniswap v4 and the dynamic-fee Slipstream factory are not traded (no validated fill model).
