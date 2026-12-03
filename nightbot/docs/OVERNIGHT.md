# Overnight build log (owner asleep, steps self-approved until 10:00 LA)

Everything below is DRY. Nothing traded, nothing was sent to the exchange, no rule numbers were changed.

## Step 13 — Chief (11:15 UTC)
- agents/chief.py: vetoes (Regime/Risk absolute, others unless override), weighted score, 5-of-6 rule,
  bands (BUY full / BUY x0.7 / WATCH / SKIP), 15-min skip cooldown, lock per coin, Sentiment clamped to 10%,
  weekly weight suggestion (live only after "ok weights"), exit share (one signal 50%, two+ all).
- Decision rows now carry config hash, vetoes and every vote's score.
- Replay of night 2026-12-01 (23:00-06:15 LA, 17 coins, every 5 min), dry run, NOT a result:
  1,479 decisions: 0 BUY, 0 WATCH, 1,479 SKIP. Every skip: 09 Risk veto.
  21 of them had a live chart setup (MON, ADA, ETH, QNT, SOL, UNI), e.g.
    [23:00] CHIEF SKIP MON | Risk veto: fees + slippage 1.20% = 44% of the stop (max 25%)
    [00:15] CHIEF SKIP SOL | Risk veto: stop 0.50% under 0.6%: too tight, noise
    [00:15] CHIEF SKIP UNI | Risk veto: fees + slippage 1.20% = 182% of the stop (max 25%)
- Why: at ccxt's base-tier maker fee (0.6%/side, no API keys yet) costs are 1.2% round trip; the 25% rule
  then needs a stop of at least 4.8%, and stops over 6% are vetoed. Majors' 1.2x ATR stops were 0.4-0.6%.
  Your real fee tier (known once keys are in .env) decides how wide that window is.

## Step 15 — Managing positions (11:35 UTC)
- manage/exits.py: one pure ladder used live and in replay. Stop -1.2 ATR; TP1 +1 ATR sells 40%, stop to entry
  + fees in and out; TP2 +2 ATR sells 30%; runner trails 1.5 ATR under the highest close (1.0 after 04:30,
  0.6 after 06:15). No TP1 after 90 min: close half; after 150 min: the rest. 06:50: close all at the bid
  unless /hold (max 1, trail 1.0). Stops only move up (tested on 300 random paths). Exit record per trade.
- manage/positions.py: the live manager. Closed 1m candles go through the ladder; each exit is a limit sell at
  the bid (unfilled rest cancelled; nothing filled = look again next tick); the exchange stop is replaced
  new-first, the old one cancelled only after the new one is live. A filled exchange stop closes the position.
  No re-entry in a coin for 30 min after a stop-out (checked in Executor.enter).
- Signals live: whale dump (50%), regime flip to RISK-OFF (stop to 0.8 ATR under the price, once). p_win
  under the exit line is NOT wired live yet (needs the forecaster on open coins) — see OPEN_QUESTIONS p15.
- Proof: `python main.py exits --db data/step5.db --night 2026-11-28` — 2 REPLAYED trades (not results; entry
  forced at a real breakout that held, the desk's vetoes not asked, $1,000 each, maker 0.6% in, taker 1.2% out):
    FIGHT B: TP1 40% @0.00334765, stop -> entry, then stopped at entry 60% @0.00333 (gap): -$0.81 (-0.02R)
    FIGHT C: TP1 + TP2 in one candle, trail 0.00354757 -> 0.00369757, trail exit @0.00359: +$15.50 (+0.37R)
  Fees were $18.21 and $18.41 per trade: at the base tier, fees eat most of a 1-ATR move.
  Only 4 breakouts held on 2026-11-28 and none on 11-29..12-02 (data/step5.db), so both trades are FIGHT.

## Step 16 — Journal and self-review (11:40 UTC)
- core/pnl.py: the one formula (pnl = sells - buys - fees, R = pnl / risk at entry). The exit ladder, the
  position manager, the positions row and the journal all use it; a test runs a DRY entry -> TP1 -> stop and
  checks they agree to the cent. Positions now store risk_usd at entry (from Risk's vote, scaled to the fill).
- report/journal.py: trades from real orders, night numbers (trades, PnL, R, avg win/loss, best/worst, skips by
  who stopped them, max open risk), daily files journal/<night>.md/.csv/.json (json keeps only votes that
  changed: they repeat every 5 s), gzip after 90 days (never deleted).
- report/review.py: agent scorecard ("right" = +1 ATR before -1 ATR within 4 h; one YES per agent per coin per
  15 min), drift alarm (14-day 15 pts under 60-day), review max 8 lines, one suggestion saved as "waiting for ok
  or no" (never applied), weekly summary function (R by day/regime/agent + 3 lessons).
- Proof: `python main.py review --db data/step5.db --night 2026-12-01` (a REPLAY, not a result):
    trades 0 | skips 8 (Risk 8) | Debate 7 YES, 1 right (0.14)
    No trades. 8 setups skipped, 2 of them went +1 ATR before -1 ATR.
    Missed: MON at 23:00 went +1.3 ATR first; stopped by Risk (fees + slippage 1.20% = 44% of the stop)
    Suggestion: no change. (2 of 8 Risk skips were right: not enough to suggest anything)
- Honest gap: in the replay Whale, Flow and Forecast never said yes — the db has no stored book or whale rows
  for that night and no trained model file, so their scorecards are empty. Live nights store all three.
- Not scheduled yet: the Sunday weekly summary and the 90-day gzip run from the morning job (step 18).

## Step 17 — Dashboard and Telegram (11:55 UTC)
- web/: FastAPI on 127.0.0.1:8080 only (refuses any other host), `python main.py web`. One dark page: top bar
  (equity, night PnL, open risk, regime, mode, heartbeat dot), live log colored by agent, selected coin's chart
  (resistance, VWAP, magnet, B/S fills, stops), whale map, the 10 agent cards with last vote + weight bar, chat
  (Bull/Bear bubbles, Chief lines, exits), risk table. Refresh every 2 s from /state; log and chat only send
  what's new. Only GET routes: nothing on the page can trade. Phone: top bar, positions, chat; rest in tabs.
  Optional password: WEB_PASSWORD in .env (basic auth, for your own tunnel). /state never carries a key (test).
  Sounds (entry click, profit chime, stop low tone, problem 2 beeps) are off until you tap "sound".
- report/push.py: your own bot via TELEGRAM_TOKEN + TELEGRAM_CHAT_ID in .env. Quiet 01:00-06:30: only entries,
  exits over $50, limits and problems sound; the rest waits for the morning. Max 12 a night, then batched every
  15 min. My choice: problems and limits are never held by the cap.
- Commands (your chat id only, others ignored and logged; each one journaled): /status /why XYZ /pause /resume
  /flat (then "/flat sure" within 60 s) /skip XYZ (until morning) /hold XYZ.
- Proof: `python main.py push-test` -> NOT SENT: there is no TELEGRAM_TOKEN in .env (the one pasted in chat
  earlier must be revoked; put a new one in .env yourself, then run push-test).
  Screenshots of the 12-01 replay: docs/proof/dash_desktop.png, docs/proof/dash_phone.png
  (`python main.py web --db <replay journal db> --candles-db data/step5.db --at 2026-12-02T07:20:00+00:00`).
- Found and fixed: /state took 3.3 s on a night of votes; indexes on votes/decisions -> 10 ms.

## Step 18 — Morning report and replay (12:10 UTC)
- `make replay N=60`: the full desk over the last N nights on the paper desk (core/paper.py: honest maker fills
  on 1m candles, the step 15 exit ladder, taker exits), 4 nights at a time, one replay db, report in
  replays/DATE-HASH-n60.md (+ sample charts). Same night twice = identical rows (test + real night 11-28).
- `make compare`: config.yaml vs config.test.yaml on the same nights; tune 1-40 / judge 41-60; wins only if net
  R is better AND max drawdown isn't >10% worse; overfit flag (helps in 1 regime/session only); refuses a 4th
  rule change in 7 days. config.yaml is never written (test). You decide; nothing is merged.
- Morning report (report/morning.py) runs at 07:05 local from the desk (journal files, scorecard, review,
  journal/<night>-morning.md, gzip >90 days, Sunday weekly), push = link + 3 lines.
- Faster chart history (binary search + one history per tick): one night 24 s -> 8.5 s alone.
- PROOF, `make replay N=60` (nights 2026-10-03 .. 2026-12-01, A REPLAY, NOT A RESULT):
    trades 0 · net R +0.00 · max drawdown 0.00% · 4.8 min on 4 processes
    skips 764 (Risk 703, Regime 59, Whale 2) · 351 of them went +1 ATR before -1 ATR
    check nights 41-60: 0 trades, 295 skips (Risk 251)
  21 nights took 20-26 s each while 4 ran together next to the live dry night (alone: 8.5 s).
- The big finding (no rule changed): at base-tier fees (0.6% maker in, 1.2% out = ccxt table, no keys yet),
  Risk's "costs max 25% of the stop" needs a stop of ~4.8%+, but the stops are 1.2 x 15m ATR = 0.4-1.3% on
  most coins. So Risk vetoes every setup and the desk never trades. Your real fee tier decides this.
- Morning report on the 12-01 replay:
    NIGHT 2026-12-01 · CHOP → TREND 00:15 → CHOP 02:15
    trades 0 · 0W 0L · +$0.00 · +0.0R
    skips 12 · Risk 12
    missed MON +1.3 ATR (Risk veto: fees + slippage 1.20% = 44% of the stop (max 25%))
    agents: Debate 0.12, Chart 0.00
    suggest: none
- Not run yet: the 3 older "season" blocks (`--seasons`); the db starts 2026-08-05, so only ~2 blocks exist.

## Step 19 — going live (self-approved overnight, DRY only, LIVE NOT set)
- `make golive` prints the checklist and the gates for the current stage. It changes nothing.
- Run at 12:05 UTC on data/step5.db: VERDICT NOT READY, stay DRY.
    NO  keys (none in .env) · YES .env not in git · ?  secrets in logs/state (no secrets to look for)
    NO  config hash approved (none recorded: you write data/approved_config_hash)
    ?   kill switch, /flat, watchdog on live small (only possible live) · NO balance check (needs keys)
    NO  Telegram (no token: revoke the pasted one, make a new one) · NO sleep gaps (this container idled)
    ?   clock sync (checked at every desk start)
    Gates (replay): FAIL net R +0.00 (no replay with the current config hash; old one had 0 trades)
                    PASS DD 0% · PASS 0 mismatches · PASS 0 orders without stop · n/a dry fills · PASS tests
- Executor has an `allow` hook; core.golive.live_allow = stage size x0 means no orders, then the autonomy
  level (0 ideas only, 1 confirm, 2 max 2 entries, first live night max 2). LIVE is still refused in wire_exec.
- 8 new tests incl. "no code writes .env, MODE, the stage or the autonomy level". 273 pass.

## Page 20 — "v2.0 is done when" (no step number, no tag)
- README.md: set up, start, pause/resume/close from Telegram, stop, every morning, update, going live.
- ideas.md: the v2.1 wish list, not built.
- `make test` now also checks coverage over 80% (fail_under 80): 80.9%, 278 tests pass, lint and mypy clean.
  New tests: the owner commands (/status /why /pause /resume /flat /skip /hold) and the paper desk fills.
- Morning report: "no trades 3 nights: vetoed most Risk N · ..." (page 20 troubleshooting). It shows; it loosens
  nothing.
- Still open on page 20 "done": 10 DRY run nights with reports, 7 mornings in a row without fixes, and the
  dashboard, pushes and /commands working from your phone (needs your new Telegram token).

## Step 14 — live DRY night (self-approved overnight, tag on 2542486)
- Ran 11:16-13:14 UTC on the real Coinbase feed, MODE=DRY, $10,000 paper, then stopped at its planned
  timeout (exit 124 = my 7080 s cap, not a crash).
- Result: 0 orders, 0 fills. 3,444 Chief SKIPs, every one a Regime veto (RISK-OFF 2/2). Risk would have
  vetoed too: fees + slippage 1.20% = 44-80% of the stop (max 25%).
- Errors, not hidden: one ccxt websocket error at 12:55:57 UTC, "too many L2 streams requested in a single
  session" (Coinbase caps order-book subscriptions per connection). It was raised inside ccxt's own receive
  loop, so the desk's retry never saw it. The desk kept running. A coin whose book stops updating votes NO in
  Flow (book_max_age_s 3), which is the page 20 rule "data stale: that coin = no". Also some "agent timeout"
  warnings (that agent's vote = no).
- Suggestion (not applied): spread the order-book subscriptions over 2 websocket connections, or subscribe
  only to the shortlist's top coins. Your call: see OPEN_QUESTIONS p14.
