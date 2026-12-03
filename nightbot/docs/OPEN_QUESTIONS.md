# Open questions (asked before step 1)

Answered:
- Location: `nightbot/` inside the basebot repo (2026-12-02).
- Time zone: America/Los_Angeles (2026-12-02).
- Coins: every spot pair that passes the Scanner (2026-12-02).
- Sentiment sources: exchange announcements only (2026-12-02).
- Exchange: Coinbase Advanced Trade account, API keys (2026-12-02).
- Session table: keep UTC as page 4 wrote it (2026-12-02).
- Libraries pyyaml, uvicorn, pytest-cov: approved with step 2 (2026-12-02).
- Quote currency: USD pairs, reserve in USD (2026-12-02). USDC pairs are aliases of USD pairs on Coinbase.
- Telegram: bot exists; token + chat id go in .env by the owner, never in chat.

Still open, with the default I will use until you answer:

| Page | Question | Default |
|---|---|---|
| p3/p6 | On-chain transfer feed + exchange wallet list | none; whale score uses tape only, chain part = 0 |
| p6 | With no chain feed, the 0.25 chain weight is always 0: whale tape buys alone top out at 0.45, under the 0.5 yes bar | ANSWERED 2026-12-03: keep page weights, no change. Whale says yes only with a buy cluster too |
| p7 | Which ATR (page lists 5m and 1h) | 1h ATR for break strength, magnet room, same-level; 5m ATR for the retest touch |
| p7 | Retest is a 5m candle, breakout a 15m one | volumes compared per minute (5m vol / 5 vs 15m vol / 15) |
| p7 | "Kills the setup for 2 h" | the whole coin: no Chart "yes" on it for 2 h after a failed retest |
| p7 | Grade B and the 1h trend | B = all six rules, retest not in yet; the 1h trend is only required for A (as written) |
| p8 | Fees vs the 0.35% round-trip cap: Coinbase US entry tier is reported as 0.90% taker / 0.50% maker (Sep 2026 schedule; unverified until your keys are in .env), so every trade fails the cap | ANSWERED 2026-12-03: C, post-only limit (maker) orders; cost = maker fee x2. Cap stays 0.35%, so the entry tier (0.50% maker) is still vetoed. Page 14's "limit at ask + 0.05%" crosses the spread: step 14 will be built as post-only instead |
| p8 | Planned size before the Risk Manager exists (step 12) | the largest test size, $10,000 (strictest) |
| p8 | Slippage measured from where | from the best price; cost to trade = taker fee x2 + spread + slippage in + slippage out |
| p8 | When is a wall "pulled" | price still inside the visible book and the size gone; scrolling out of the 50-level window or being traded through does not count |
| p8 | Funding / OI | Coinbase spot has no perps: neutral, never a veto |
| p9 vs p3 | 120 training days of 1m labels, but 1m candles are kept 30 days | Forecaster runs on 5m candles (kept 180 days) for returns, VWAP, volume and labels, live and in training |
| p9 | Samples | one per Chart setup: at the breakout close (retest pending) and at a held retest |
| p9 | Trade count ratio, Order Flow depth balance | no history to train on: missing (NaN) in training and live |
| p9 | Regime in training | two raw readings 15 min apart; if they differ, the earlier one |
| p9 | Isotonic holdout | newest 20% of training days; a bin needs 30 test samples to be judged |
| p9 | First model | trained on the 112 days the db holds (page: 120); not activated: calibration failed |
| p11 | Debate LLM | off |
| p3/p9/p18 | No history for book/tape/posts | Flow, Whale, Sentiment vote neutral in replay and as features |
| p18 vs p3 | Seasons need ~150 days, backfill is 120 | backfill 180 days |
| p10 vs p13 | Sentiment cap 10% vs equal weights | clamp Sentiment's effective share to 10% |
| p12 | 3 x 0.8% > 2% open risk | third entry is resized to fit 2% |
| p14/p15 | Moving a spot stop locks coins twice | cancel old, place new at once; failed stop = market close |
| p4 | Weekend nights | nights starting Friday and Saturday |
| p2/p10 | Chart lib, sentiment and translation models | proposed by name before use |
