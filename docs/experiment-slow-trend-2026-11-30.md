# Experiment: slow_trend (pre-registered 7da4cd4) — FAILED

Plan: `research/plans/2026-11-30-slow-trend.yaml` (committed before any run). Development data only;
holdout still locked and unused. Reproduce: `python -m basebot.regimes experiment`.

```
experiment: slow_trend (pre-registered: research/plans/2026-11-30-slow-trend.yaml)
tokens: KTA, DRB, XDP, ELSA; development data only; holdout Oct 25 19:33 PT .. Nov 30 13:00 PT stays LOCKED; SHORT HISTORY

== costs x1 ==
fold  test window     avg days  on   trades    agent  buy&hold
   1  Jul 02-Jul 16         7  no        0    +0.00%    -6.24%
   2  Jul 16-Jul 30         7  no        0    +0.00%    -8.25%
   3  Jul 30-Aug 13         7  no        0    +0.00%    -8.84%
   4  Aug 13-Aug 27         7  no        0    +0.00%  +200.61%
   5  Aug 27-Sep 10         4  no        0    +0.00%    +5.71%
   6  Sep 10-Sep 24         4  no        0    +0.00%    -2.82%
   7  Sep 24-Oct 08         7  no        0    +0.00%   -19.20%
   8  Oct 08-Oct 22         7  no        0    +0.00%    +3.62%
   9  Oct 22-Oct 25         7  no        0    +0.00%    -6.97%
total: agent +0.00% vs buy&hold +88.62%  |  trades 0 (win 0%)  |  max drawdown 0.00%  |  costs $0.00

== costs x2 ==
fold  test window     avg days  on   trades    agent  buy&hold
   1  Jul 02-Jul 16         2  no        0    +0.00%    -8.49%
   2  Jul 16-Jul 30         2  no        0    +0.00%   -10.66%
   3  Jul 30-Aug 13         2  no        0    +0.00%   -11.04%
   4  Aug 13-Aug 27         2  no        0    +0.00%  +189.75%
   5  Aug 27-Sep 10         2  no        0    +0.00%    +3.11%
   6  Sep 10-Sep 24         2  no        0    +0.00%    -5.11%
   7  Sep 24-Oct 08         2  no        0    +0.00%   -21.05%
   8  Oct 08-Oct 22         2  no        0    +0.00%    +1.47%
   9  Oct 22-Oct 25         2  no        0    +0.00%    -8.93%
total: agent +0.00% vs buy&hold +50.43%  |  trades 0 (win 0%)  |  max drawdown 0.00%  |  costs $0.00

== pre-registered pass criteria ==
  FAIL  profitable after costs
  FAIL  beats buy-and-hold
  PASS  max drawdown < 15%
  FAIL  at least 20 trades
  FAIL  still profitable with costs doubled

RESULT: FAILED (a failed test stays failed)
```

Every 28-day training window lost money after costs, so the strategy was switched off in every
test window (0 trades). Note: buy-and-hold here is compounded fold by fold (re-bought each window),
so it differs from the Gate 3 figure (+42%, one continuous hold).

## Diagnosis (development data, whole period, no tuning)
| average | gross (no costs) | real costs | trades | typical hold |
|---|---:|---:|---:|---:|
| 2 days | +2.5% | -14.3% | 130 | 6 h |
| 4 days | +4.3% | -13.8% | 144 | 12 h |
| 7 days | +8.0% | -14.7% | 138 | 14 h |

The exit fires when any 15-minute close dips below the multi-day average, so 15-minute noise ends
trades within hours. Before costs there is a small positive result that grows with the average
length; after ~1.5% round-trip costs it is clearly negative. Any variant (e.g. exits on daily
closes) is a NEW hypothesis and must be judged on data not yet seen.
