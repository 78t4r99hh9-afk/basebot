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
| p6 | With no chain feed, the 0.25 chain weight is always 0: whale tape buys alone top out at 0.45, under the 0.5 yes bar | keep page weights; Whale says yes only with a buy cluster too. Option: rescale the two live parts when no chain feed (your call) |
| p11 | Debate LLM | off |
| p3/p9/p18 | No history for book/tape/posts | Flow, Whale, Sentiment vote neutral in replay and as features |
| p18 vs p3 | Seasons need ~150 days, backfill is 120 | backfill 180 days |
| p10 vs p13 | Sentiment cap 10% vs equal weights | clamp Sentiment's effective share to 10% |
| p12 | 3 x 0.8% > 2% open risk | third entry is resized to fit 2% |
| p14/p15 | Moving a spot stop locks coins twice | cancel old, place new at once; failed stop = market close |
| p4 | Weekend nights | nights starting Friday and Saturday |
| p2/p10 | Chart lib, sentiment and translation models | proposed by name before use |
