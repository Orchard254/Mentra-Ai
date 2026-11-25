# Counterbalanced complete-recipe run — FAILED at fixed gates (2026-11-25)

Pre-registered correction of the broken-chain order confound (`BROKEN_CHAIN_CONFOUND.md`);
owner-approved run. Seed 27182, 2800 steps, 4847 s wall, weights `b08fff99197f…`.
Research arm, no promotion, `c91a3c2d…` frozen.

## Result
| Gate | Value | Previous run | Verdict |
|---|---:|---:|:---:|
| sealed ≥0.95 + per-class ≥0.95 | 0.9146 (yes 0.912, no 0.917) | 0.8771 | FAIL (improved) |
| held ≥0.90 (unseen labels/phrasings) | **0.9250** (yes 0.950, no 0.900) | 0.8875 | **PASS** |
| held-same-form ≥0.90 | **0.9281** (yes 0.956, no 0.900) | 0.8781 | **PASS** |
| broken ≥0.90 | 0.5125 (yes 0.658, no 0.367) | 0.2896 | FAIL (improved, yes-bias) |
| prior retention ≥0.95 | two-hop 1.000, category 0.9938, others 1.000 | intact | PASS |
| letter Δ ≤+0.40 | +0.0927 | — | PASS |

## What changed
Counterbalancing fact order removed the recency shortcut: broken-chain accuracy rose 0.2896 →
0.5125, and **both held gates now pass for the first time** (0.9250 / 0.9281). So removing the
generator confound was the right diagnosis and fix. The student now generalizes the comparison to
unseen labels and unseen phrasings above the fixed bar.

## Why it still fails
- sealed 0.9146 < 0.95 — the in-distribution exam is now the tighter constraint, with balanced
  per-class recall (0.912 / 0.917), so no one-sided shortcut.
- broken 0.5125 with yes-rec 0.658 / no-rec 0.367: with both chains stated (after counterbalancing),
  the student defaults to "yes" when the queried group is *mentioned anywhere*. It has not learned
  to bind the query to the subject's own chain. This is the remaining structural gap.

## Decision
One decisive gate failure stops the data-only line per pre-registration. No further data-only run.
Invoke `FALLBACK_DECISION_PLAN.md`: re-run the string-disjoint probe with positive control on this
checkpoint, then choose the intervention. Architecture changes require owner direction.
No promotion; `c91a3c2d…` frozen.
