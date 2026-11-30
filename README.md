# basebot

Paper-only research and trading agent for Base-chain meme coins.
No wallet, private key or live order path exists in this build.

## Current state (2026-11-30): WATCH-ONLY
- Master settings in plain English: `config.yaml` (owner-confirmed, Gate 1).
- Regime agent: `src/basebot/regimes/` (4 regimes, one strategy file per regime, brake, filter).
- Gate reports: `docs/gate2-2026-11-30.md` (tagger, no-future-data proof),
  `docs/gate3-2026-11-30.md` (walk-forward: no edge; holdout locked and unused).
- Running it: `docs/WATCH.md` (server setup, copy-paste). `python -m basebot.regimes --help`.

The sections below describe the earlier design (still tested, not running).

## Layout
- `config/risk.yaml`: every risk limit and token/pool screen. Code reads limits only from here.
- `config/data.yaml`: operational data-source settings (URLs, rate limits, retries, latency budget).
- `src/basebot/config.py`: strict loaders. Missing, unknown or out-of-range keys refuse to start.
- `src/basebot/types.py`: typed messages (`Decision`, `MarketQuote`, `Portfolio`, `RiskState`, `Verdict`).
- `src/basebot/risk.py`: `RiskEngine`, the only thing that can approve an order.
- `src/basebot/constants.py`: protocol/unit constants only (selectors, ABI sizes). No limits.
- `src/basebot/data/`: read-only market data
  - `sources.py`: GeckoTerminal (discovery), DexScreener (pool state), GoPlus + Honeypot.is (safety)
  - `rpc.py`: Base JSON-RPC, `eth_call`/`eth_blockNumber` only, pool reads batched via Multicall3;
    Uniswap v4 via PositionManager (keys), StateView (state) and V4Quoter (fills)
  - `snapshot.py`: hot-path snapshot (DexScreener + on-chain in parallel, latency measured)
  - `safety.py`, `screens.py`: fail-closed token and pool screens
  - `http.py`: transports (real, record, replay) and rate limiting
- `src/basebot/execution/`: paper trading
  - `amm.py`: swap simulation (v2 constant product; concentrated liquidity walking real ticks)
  - `quote.py`: all-in fill quotes from fresh on-chain state (fee, impact, tax, haircuts, gas)
  - `ledger.py`: SQLite ledger (cash, positions, fills, equity, persisted risk state, audit log)
  - `broker.py`: paper broker, executes approved verdicts only
  - `trader.py`: the order path: screens → quote → risk verdict → broker
- `config/execution.yaml`: paper fill model (validated factories, haircuts, gas).
- `config/strategy.yaml`: every reflex threshold (features, regime, entries, exits, calibration).
- `src/basebot/reflex/`: the fast path
  - `bars.py`, `features.py`, `regime.py`: bars, feature vectors (no lookahead), regime detector
  - `strategy.py`: `Reflex.decide(state) -> Decision`; `check_exit` is shared by live, labels and backtest
  - `model.py`: logistic score + isotonic calibration; `CalibrationArtifact.validity()` gates `calibrated`
- `src/basebot/research/`: history fetch, labeling, purged time splits, fitting, portfolio backtest
- `src/basebot/brain/`: the slow path. Nightly LLM review over a JSON summary of our own data;
  returns structured proposals for `strategy.yaml` that code validates and evaluates offline.
  Only a human applies them (`apply ID --operator NAME`). Never imported by the order path.
- `config/brain.yaml`: model, effort, which strategy sections the brain may touch (code-capped).
- `src/basebot/runner/`: the 24/7 loop (snapshot -> bars -> mark -> exits -> entries -> health),
  kill switches, alerts, and the nightly fetch -> fit -> review job.
- `src/basebot/universe.py`: the one definition of a tradable pool (research and runner).
- `config/runner.yaml`, `deploy/basebot.service`, `docs/RUNBOOK.md`: operations.
- `docs/`: research run reports.
- `src/basebot/scan.py`: CLI that runs discovery → snapshot → screens and prints a table.
- `src/basebot/quote.py`: CLI that prints live round-trip cost breakdowns.
- `scripts/validate_amm.py`: checks the fill simulation against on-chain DEX quoters.

## Operate
See `docs/RUNBOOK.md`. `python -m basebot.runner run` starts the paper loop.

## Dev
    python -m venv .venv && .venv/bin/pip install -e '.[dev]'
    .venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest
    .venv/bin/pytest -m live                                 # opt-in: real APIs
    .venv/bin/python -m basebot.config config/risk.yaml      # validate a config
    .venv/bin/python -m basebot.scan                         # live read-only scan
    .venv/bin/python -m basebot.scan --record tests/fixtures/scan_live.json  # refresh fixture
    .venv/bin/python -m basebot.quote                        # live round-trip costs
    .venv/bin/python scripts/validate_amm.py                 # sim vs on-chain quoters
    .venv/bin/python -m basebot.research fetch               # bar history (slow, rate limited)
    .venv/bin/python -m basebot.research fit                 # labels, model, calibration report
    .venv/bin/python -m basebot.research backtest            # out-of-sample vs baselines
    .venv/bin/python -m basebot.research decide              # live reflex decisions, no orders
    .venv/bin/python -m basebot.brain review --dry-run       # context the brain would see
    ANTHROPIC_API_KEY=... .venv/bin/python -m basebot.brain review   # nightly review (Claude API)
    .venv/bin/python -m basebot.brain list | show ID | apply ID --operator NAME | reject ID --operator NAME
