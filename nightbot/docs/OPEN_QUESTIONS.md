# Open questions (asked before step 1)

Answered:
- Location: `nightbot/` inside the basebot repo (2026-12-02).
- Time zone: America/Los_Angeles (2026-12-02).
- Coins: every spot pair that passes the Scanner (2026-12-02).
- Sentiment sources: exchange announcements only (2026-12-02).
- Telegram: bot exists; token + chat id go in .env by the owner, never in chat.

Still open, with the default I will use until you answer:

| Page | Question | Default |
|---|---|---|
| p2 | Exchange: "Coinbase wallet" = Coinbase Advanced Trade account, or the self-custody Coinbase Wallet app? Quote USDT, USD or USDC? | asked 2026-12-02 |
| p3/p6 | On-chain transfer feed + exchange wallet list | none; whale score uses tape only, chain part = 0 |
| p11 | Debate LLM | off |
| p3/p9/p18 | No history for book/tape/posts | Flow, Whale, Sentiment vote neutral in replay and as features |
| p18 vs p3 | Seasons need ~150 days, backfill is 120 | backfill 180 days |
| p10 vs p13 | Sentiment cap 10% vs equal weights | clamp Sentiment's effective share to 10% |
| p12 | 3 x 0.8% > 2% open risk | third entry is resized to fit 2% |
| p14/p15 | Moving a spot stop locks coins twice | cancel old, place new at once; failed stop = market close |
| p4 | Weekend nights | nights starting Friday and Saturday |
| p2/p10 | Chart lib, sentiment and translation models | proposed by name before use |
| p4 | Session table is in UTC; in California the 23:00-07:00 night is 07:00-15:00 UTC (no overlap) | asked 2026-12-02 |
