# Night Bot v2.0

A night desk of 10 agents and a Chief that trade spot breakouts on Coinbase Advanced (USD) while you sleep.
It starts in **DRY** (paper fills from the live feed). Only you can switch it to LIVE, and only after
`make golive` shows every line YES and every gate PASS (page 19).

The rules that never change are on page 20: no withdrawals, transfers, converts or bridges; no leverage, margin
or perps; a stop on the exchange for every position; no rule, size or autonomy level raised by the desk.

## Set up (once)

```
make setup              # venv, packages, db, prints the config hash
cp .env.example .env    # then fill it in yourself, on your machine
```

`.env` holds the exchange key (trade ON, withdrawal OFF, IP whitelist ON), your Telegram bot token and chat id,
`MODE=DRY` and an optional dashboard password. It is gitignored. Never paste a key into a chat.

## Start

```
make night              # the night loop (it waits for the night window by itself)
make watchdog           # in a second terminal: restarts the desk once, then pushes DESK DOWN
make web                # dashboard on http://127.0.0.1:8080 (local only)
```

## Pause, resume, close

From Telegram (your chat only):

| command | what it does |
|---|---|
| `/status` | equity, night PnL, regime, open positions |
| `/why XYZ` | the last decision on a coin and every agent's vote |
| `/pause` | no new entries; open positions are still managed with their stops |
| `/resume` | entries allowed again (also clears the kill switch's pause) |
| `/skip XYZ` | no entries in that coin until the morning |
| `/hold XYZ` | the 06:50 close skips it (max 1) |
| `/flat` | closes every desk position at market and pauses; asks you to answer `sure` within 60 s |

The desk only ever touches coins it bought itself. Your own coins are not its business.

## Stop

`Ctrl-C` in the `make night` terminal stops the desk. Stop the watchdog first or it restarts the desk once.
In LIVE the protective stops stay on the exchange after a stop; send `/flat` first if you want to be out.

## Every morning

The morning report (max 8 lines) arrives in Telegram at 07:05 and lands in `journal/`. `make review` shows the
last review again. The desk suggests at most one change; it never applies one.

## Update

```
git pull
make setup              # picks up new packages
make test               # tests, lint, types, coverage (must stay over 80%)
make golive             # the checklist again: the config hash changes when config.yaml changes
```

Rule changes: copy `config.yaml` to `config.test.yaml`, change it there, and run `make compare` to see both
side by side on the same nights. Only you copy a change into `config.yaml`. Then write the new hash into
`data/approved_config_hash` (`make golive` shows it).

Model rollback: `make model ID=2026-11-29`.

## Going live (page 19)

Replay 60 nights → DRY 10 real nights → live small (x0.25) → live half (x0.5) → live full (when you say so).
You set the stage in `data/desk_state.json` and `MODE=LIVE` in `.env`, by hand. The desk never does either.
