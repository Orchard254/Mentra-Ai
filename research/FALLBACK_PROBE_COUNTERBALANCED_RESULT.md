# Fallback probe on the counterbalanced checkpoint — RESULT (2026-11-25)

Pre-registered in `FALLBACK_DECISION_PLAN.md` (`c53d4fb0`). Read-only on
`output/complete-recipe-counterbalanced/seed-27182/step-00002800.pt` (weights `b08fff99197f…`).
String-disjoint ridge probes with row-split positive control; 1440/1440 rows; fixed labels from
`FreshVocab(EXAM_SEED)` over the trainer's 8 templates. No training, no promotion.

## Result
Behavior on probe-test rows: **0.9361**.

| Layer | real | shuffle max | positive control |
|---|---:|---:|---:|
| L0 | 0.490 | 0.572 | 0.571 |
| L1 | 0.490 | 0.551 | 0.646 |
| L2 | 0.506 | 0.556 | 0.728 |
| L3 | **0.824** | 0.568 | 0.983 |
| final | **0.877** | 0.594 | 0.988 |

## Branch decision (criteria fixed before this result)
- Branch A (H0: real ≤ shuffle): not met.
- Branch C (control fails): not met — control 0.988 at final.
- **Branch B selected:** real ≥0.80 and > shuffle at L3 (0.824) and final (0.877).
  The label-invariant equality code now exists and is decodable.

## Interpretation with the error analysis
Branch B says the comparison information is available; the remaining failure is not missing
information. `BROKEN_CHAIN_ERROR_ANALYSIS.md` sharpens it: on two-chain passages the student uses
"queried group was mentioned last" (yes 0.917 when true chain is last, 0.333 when it is first). So
the decision path binds to **recency** rather than to the subject's own chain. Behavior on the
single-chain probe rows is 0.9361 — the equality code works when there is only one chain.

## Decision
- Data-only curriculum changes stop here: the equality code has been learned; more label variety
  cannot fix subject binding (review agrees).
- Next is a **decision-path / binding intervention**, to be designed with a documented rationale,
  fixed gates and owner direction before any implementation (architecture boundary per AGENTS.md).
- No promotion; no gate widening; `c91a3c2d…` frozen.
