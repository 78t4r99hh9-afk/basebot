# Research round 1 (2026-11-30): pre-registered, no edge found

Plan: `research/plans/2026-11-30.yaml` (committed in b72d938 before any hypothesis ran).
Results: `research/plans/2026-11-30.results.json`. Reproduce:
`.venv/bin/python scripts/research_round.py research/plans/2026-11-30.yaml`

Development data = samples whose label horizon ends before 2026-11-25 07:30 UTC, split
by time into train / calibrate / dev-test with an embargo. Pass criteria (all required on
dev-test): ECE <= 0.05, >= 30 trades above the 0.60 floor, win rate >= 0.60 and positive
average net return above the floor.

| hypothesis | pools | dev candidates | win rate (all) | avg net / trade (all) | dev-test n | ECE | AUC | max calibrated p | result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline (reference) | 14 | 570 | 0.209 | -2.40% | 185 | 0.100 | 0.545 | 0.286 | - |
| H1 wide exits (TP 20 / SL 8, 12 h) | 14 | 564 | 0.259 | -2.28% | 188 | 0.162 | 0.500 | 0.273 | fail |
| H2 pools >= $250k | 8 | 477 | 0.239 | -2.10% | 116 | 0.124 | 0.543 | 0.313 | fail |
| H3 trailing-only (TP 50 / SL 6, 24 h) | 14 | 564 | 0.287 | -1.72% | 151 | 0.230 | 0.500 | 0.349 | fail |

## Conclusion
- No hypothesis produced a single trade with calibrated P(profit) >= 0.60, and every
  calibration failed the ECE gate. The hold-out was **not** used and remains clean for a
  future round.
- The model has no ranking skill (AUC 0.50-0.55). The entry filter selects trades that
  lose about 2% after costs whatever the exits are.
- Direction of the evidence: longer, trailing exits (H3) lose least (-1.72%) and larger
  pools (H2) cost less (-2.10% vs -2.40%), but neither comes close to break-even.

## What would change this
- More data: ~2 weeks and 14 pools is one market regime. The runner now records its own
  snapshots; a month of them would allow a properly sized round.
- A different signal, not different exits: new-launch dynamics (needs Uniswap v4 support,
  where most new memes trade), or cross-sectional relative strength across pools.
- Lower real costs: the 70 bps/side paper haircut is a guess; shadow fills (gate 7) would
  measure it.

Fixed during the round: AUC ignored ties (constant predictions reported 0.0 instead of 0.5).
Reporting only; it does not affect any pass/fail gate.
