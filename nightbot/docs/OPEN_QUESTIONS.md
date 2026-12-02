# Open questions (asked before step 1)

Answered:
- Location: `nightbot/` inside the basebot repo (answered "Ok", 2026-12-02).

Still open, with the default I will use until you answer:

| Page | Question | Default |
|---|---|---|
| p2 | Exchange | Bybit spot (from the .env template) |
| p3/p5 | Coins | every USDT spot pair that passes the Scanner |
| p3/p6 | On-chain transfer feed + exchange wallet list | none; whale score uses tape only, chain part = 0 |
| p10 | News / social sources | exchange announcements only |
| p17 | Telegram bot | you create it, token + chat id go in .env yourself |
| p4/p17 | Time zone | must be answered before step 4 |
| p11 | Debate LLM | off |
| p3/p9/p18 | No history for book/tape/posts | Flow, Whale, Sentiment vote neutral in replay and as features |
| p18 vs p3 | Seasons need ~150 days, backfill is 120 | backfill 180 days |
| p10 vs p13 | Sentiment cap 10% vs equal weights | clamp Sentiment's effective share to 10% |
| p12 | 3 x 0.8% > 2% open risk | third entry is resized to fit 2% |
| p14/p15 | Moving a spot stop locks coins twice | cancel old, place new at once; failed stop = market close |
| p4 | Weekend nights | nights starting Friday and Saturday |
| p2/p10 | Chart lib, sentiment and translation models | proposed by name before use |
