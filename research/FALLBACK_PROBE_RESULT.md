# Fallback probe on the failed complete-recipe checkpoint — RESULT (2026-11-25)

Pre-registered in `FALLBACK_DECISION_PLAN.md` (`c53d4fb0`); run on
`output/complete-recipe-composition/seed-27182/step-00002800.pt` (weights `a7846048…`).
Read-only, no training, no promotion.

## Method correction (Rule 4)
First run failed with an empty probe-train set: `build_fresh_rows(..., 'development')` draws only
from the held pool. Fixed by building train-pool rows with `split='train'` and test-pool rows with
`split='development'` (1440 each) — a true string-disjoint split. Script: `fallback_probe.py`.

## Result
Behavior on probe-test rows: **0.8826** (matches the run's held 0.8875).

| Layer | real (string-disjoint) | shuffle max | row-split positive control |
|---|---:|---:|---:|
| L0 | 0.517 | 0.540 | 0.586 |
| L1 | 0.483 | 0.556 | 0.649 |
| L2 | 0.477 | 0.562 | 0.705 |
| L3 | 0.735 | 0.547 | 0.973 |
| final | **0.755** | 0.536 | **0.984** |

## Pre-registered branch decision
- Branch A (H0 still: real ≤ shuffle): **not met** — final 0.755 > shuffle max 0.536.
- Branch B (H1: real ≥0.80 and > shuffle): **not met** — final 0.755 < 0.80.
- Branch C (control fails): **not met** — control 0.984 at final, so the instrument works.
- Verdict: **mixed / inconclusive under the fixed criteria. Do not force a branch.**

## What is nevertheless clear from the numbers
The accepted parent's string-disjoint probe was 0.456–0.515 **≤ shuffle** with the same instrument
control at 1.000. The failed checkpoint's final-layer probe is **0.755 > shuffle 0.536**. So the
complete-recipe training **did create a partially decodable, label-invariant equality code** that
the parent lacked — a real change, though short of the pre-registered 0.80 bar. Behavior on the same
strings is 0.883, and the dominant behavioural failure remains broken-chain tracking at 0.2896.

## Decision
- Record as inconclusive; choose neither Branch A nor B automatically.
- Do **not** start architecture changes or another fresh-label lesson from this alone.
- Present to owner: the evidence now points at chain-subject tracking (0.29) as the largest remaining
  gap, with comparison partially learned. Any architecture-level step requires owner direction.
- No promotion, no gate widening, `c91a3c2d…` frozen.
