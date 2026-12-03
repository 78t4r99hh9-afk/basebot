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
