# basebot

Paper-only research and trading agent for Base-chain meme coins.
No wallet, private key or live order path exists in this build.

## Layout
- `config/risk.yaml`: every risk limit. Code reads limits only from here.
- `src/basebot/config.py`: strict loader. Missing, unknown or out-of-range keys refuse to start.
- `src/basebot/types.py`: typed messages (`Decision`, `MarketQuote`, `Portfolio`, `RiskState`, `Verdict`).
- `src/basebot/risk.py`: `RiskEngine`, the only thing that can approve an order.

## Dev
    python -m venv .venv && .venv/bin/pip install -e '.[dev]'
    .venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest
    .venv/bin/python -m basebot.config config/risk.yaml   # validate a config
