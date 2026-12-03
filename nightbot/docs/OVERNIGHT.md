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
