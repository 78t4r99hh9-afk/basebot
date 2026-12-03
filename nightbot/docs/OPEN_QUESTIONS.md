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

## p10 Sentiment (step 10) — defaults I chose, change any of them
- Sources (owner: exchange announcements only): Coinbase status page (incidents + scheduled maintenance),
  Advanced Trade product list (new pairs, halts, delistings), currency list (to map names to tickers).
  Public endpoints, no keys. Host status.coinbase.com added to the environment allowlist.
- Tone comes from a fixed table per announcement type (config sentiment.tones), not a model.
- The exchange's own posts skip the social-only parts: account age, spam score, the 20% per-account cap, buzz.
- Score uses a weighted tone average (sum tone*w / sum w); headlines older than 6 h count half.
- Buzz counts one mention per account per hour, so one loud account cannot fake buzz.
- An incident marked resolved/completed gets tone 0, except hard flags (veto for 24 h from creation anyway).
- Halts and delistings carry no time in the API: stamped when first seen.
- "Delayed Transactions - ETH/ERC20" is tagged to ETH only, not every ERC20 token.
- No approved source announces token unlocks, so the x0.7 unlock rule is built and tested but never fires.
- The social pipeline (spam, near-duplicates, cap, pump talk) is built and tested for a future approved source.

## p11 Bull vs Bear (step 11) — defaults I chose, change any of them
- The debate runs after agents 03-07 in the same tick and reads their votes (the loop's "judges" phase);
  time limit 3 s, late = no. The Chief (step 13) runs after it.
- Agents 01 Scanner's numbers are not passed in yet; 02 Regime is (regime + its size multiplier).
- Reasons are built from the votes' numbers only. A reason sits on the side its number leans to, and
  "passes the agent's rule" means the number crosses that agent's own threshold from config.
- "BTC near its own resistance" = BTC within 0.5 x 1h ATR under its 20-bar 15m high (chart's rule on BTC).
- "Move led by 1 whale" = the largest whale buy is over 60% of all whale buys in the window.
- RSI 60+ is a weak bear reason (1 pt); at chart.rsi_max (78) it passes (2 pts).
- Funding: Coinbase spot has no perps, so that check always answers "no data" (no reason, no points).
- LLM mode is built and tested with a fake model but off; no model is wired until you name one.
- Sunday "same bear reason wins 5+ times" suggestion is built; it needs closed trades (step 16 review).

## p12 Risk Manager (step 12) — one conflict for you, then the defaults I chose
- CONFLICT (FROM THE PAGES): the 12% position cap binds before the 0.8% risk. Biggest possible risk =
  12% x widest allowed stop 6% = 0.72% of equity; at a typical 2.4% stop it's 0.29%. The page's own log
  example ("size $1,140, risk $80, stop -4.1%") doesn't add up either ($1,140 x 4.1% = $47).
  Code follows the rules as written (both caps). Your call: keep, or raise the 12% cap.
- Correlated coins (over 0.75) share one slot AND one position's 0.8% risk (the stricter reading).
- Costs inside the risk: maker style = 2 x maker fee, no slippage; taker style adds 05 Flow's slippage.
- Page 4 and page 12 both cut size x0.5 after 3 losses; Risk applies it once (the page 12 rule).
- "Exchange not normal" = this pair halted / cancel-only / delisted on Coinbase, or a major/critical incident
  on the status page. Minor incidents (e.g. one coin's sends delayed) don't count.
- PAUSED lives in data/desk_state.json, never in .env; only /resume (step 17) clears it.
- The weekly cut is lifted only in a new week and only when you say ok.
- Until the order path exists (step 14) the desk holds nothing: the kill switch has nothing to close, and API
  errors are counted once the broker reports them. Balance check is off without API keys (DRY).

## p13 Chief (step 13) — defaults I chose
- The 15-min "no trade after a skip" starts only when the Chief skipped a live chart setup; the every-5-s
  "no breakout" skips don't start it (otherwise no coin could ever be bought).
- Weekly weight target = precision x 2 (50% right = weight 1.0), then the +-0.15 step and 0.5-1.5 clamp.
  Suggestions sit in data/weights.json until you type "ok weights".
- Replay (proof): every 5 min of the night (live is every 5 s), coins = those with candles that night (the
  scanner's shortlist isn't stored), paper equity $10,000, regime replayed from BTC candles, book from the
  stored summary rows (1 level a side), whales from the stored tape.

## p14 Execution (step 14) — defaults I chose
- Owner's choice C (maker): entry = post-only limit at the best bid (page 14's "ask + 0.05%" would cross and
  pay taker). Not filled in 20 s: cancel, re-check, retry once at the new best bid, then skip. Taker style
  (execution.order_style: taker) does exactly what page 14 says.
- Dry maker fills: only when a real trade prints THROUGH the limit, and only as much as traded through
  (queue position unknown, so this is the honest side). Maker fee; slippage 0 by definition.
- A partial fill under 60% is still kept with a stop (selling it back would cost a second fee; leaving it
  naked is never allowed). Over 60% is kept as the page says.
- Live stop = stop-limit on Coinbase, limit 1% under the trigger (max_price_dev_pct) so it still fills.
- Reconcile compares only coins the desk holds or ordered; holding MORE of a coin than the desk bought is
  the owner's own coins and is fine. A mismatch stops new entries until /resume; it never trades to fix it.
- LiveBroker is built and tested on a mocked exchange only. main.py refuses MODE=LIVE until step 19.

## p15 Managing positions — defaults I chose
- Exits sell as a limit at the bid (crossing = taker fee), as page 15 says for the 06:50 close; I used the same
  for TP1/TP2/time/signals so the fill is what the book really gives. Resting TP orders at the level would be
  maker but may never fill after a spike — your call.
- "Entry + fees" for the stop after TP1 = entry + entry fee per coin + one exit fee (taker) per coin.
- The ladder's own stop is off live (the exchange holds the stop); in replay the stop fills at min(open, stop).
- If both a target and the stop sit in one candle, the stop counts (worst case first).
- p_win < 0.45 as a live exit signal is not wired yet: the forecaster runs on shortlist coins at entry time;
  wiring it to open positions comes with step 18's replay so it can be checked first.
- A replaced stop that the exchange rejects: the old stop stays, you get a push.

## p16 Journal and self-review — defaults I chose
- "Right" needs a time limit the page doesn't give: +1 ATR before -1 ATR within 4 h (journal.right_horizon_h).
  A candle that touches both counts as wrong.
- A YES repeats every 5 s while it stays a YES: one per agent per coin per 15 min is counted.
- "Which agent should have stopped it" = the agent that said yes with the lowest 60-day precision.
- The suggestion: a drift alarm first (lower that agent's weight by one weekly step, 0.15), else a veto rule that
  stopped most of its skips that were right (at least 2), else "no change". Never applied by itself.
- The daily .json keeps votes only when they changed (otherwise ~400k rows a night).

## p17 Dashboard and Telegram — defaults I chose
- Quiet hours: problems and limits are never held by the 12-a-night cap; batches go out every 15 min.
- /flat asks "sure?"; the answer "/flat sure" counts for 60 s. /skip lasts until the end of the night window.
- Password for your tunnel: WEB_PASSWORD in .env (HTTP basic auth, user "owner"). Empty = no password, which is
  only OK while it listens on 127.0.0.1 with no tunnel.
- Sounds start off (browsers need a tap first); the "sound" button only turns sounds on/off.
- Equity on the dashboard = start of night + closed PnL (open positions are not marked to market there yet).

## p18 Morning report and replay — defaults I chose
- Replay fees come from config (replay.maker_fee_pct 0.6, taker 1.2 = ccxt base tier), not the exchange, so the
  same night twice gives the same result. Change them there once your real tier is known.
- Paper entry: post-only limit at the last 1m close; it fills only if the next 1m candle trades below it (honest
  for a maker order; 20 s can't be seen on 1m candles, so one candle is the window). Exits: the step 15 ladder on
  1m candles, taker fee.
- Every night starts at the same paper equity ($10,000); the loss streak does not carry from night to night.
- 60 nights run 4 at a time (one process each). "Seasons": 3 older blocks of 30 — the db only goes back to
  2026-08-05, so the 3rd block is partly empty and is reported as not replayed.
- Rule-change log for the 3-a-week cap: data/rule_changes.json (a list of times you merged a change). Only you
  write it; `make compare` refuses the 4th and pushes why.

## p19 Going live — defaults I chose
- Stage is read from data/desk_state.json ("stage"), default "replay". The desk only reads it; you write it.
- Approved config hash is read from data/approved_config_hash (you write it after you approve a config).
- Level 1 (confirm in Telegram) is not built: level 1 refuses entries for now. Your call if you want it.
- "Laptop doesn't sleep" is checked from gaps over 5 min in the health rows of the last 24 h.

## p14 Coinbase order-book stream limit (found in the step 14 DRY night)
- Coinbase refused one more L2 (order book) stream at 12:55 UTC: "too many L2 streams in a single session".
  Options: (a) 2 websocket connections, split the coins; (b) books only for the top N shortlist coins, others
  vote no in Flow. I'd pick (a). Nothing changed until you say which.
