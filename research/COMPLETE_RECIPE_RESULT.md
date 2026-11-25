# Complete-recipe fresh-label lesson — FAILED at fixed gates (2026-11-25)

Status: **negative under fixed gates.** Pre-registered in `COMPLETE_RECIPE_FRESH_PLAN.md`; approved
by owner after the broken-pair correction. Seed 27182, 2800 steps, 5593 s wall, weights `a7846048…`.
Research arm, no promotion, `c91a3c2d…` frozen.

## Result
| Gate | Value | Verdict |
|---|---:|:---:|
| sealed ≥0.95 + per-class ≥0.95 | 0.8771 (yes 0.887, no 0.867) | FAIL |
| held ≥0.90 (unseen labels AND phrasings) | **0.8875** (yes 0.925, no 0.850) | FAIL (narrow) |
| held-same-form ≥0.90 | 0.8781 (yes 0.919, no 0.838) | FAIL |
| broken ≥0.90 | **0.2896** (yes 0.392, no 0.188) | FAIL (dominant) |
| prior retention ≥0.95 | two-hop 1.000, category 0.9938, others 1.000, abstain 0.9833 | PASS |
| letter Δ ≤+0.40 | −0.0322 | PASS |

## What improved, what did not
- The full recipe fixed the earlier yes-collapsing problem on held strings: held yes-recall is now
  0.925 (was 0.500), and sealed 0.8771 (was 0.8667). Comparison over fresh labels is substantially
  learned — but still short of 0.95/0.90.
- **Broken-chain tracking collapsed** (0.2896, near/below chance on both classes). Balanced pairs
  with a distractor fact did not teach subject tracking; the student appears to use a shortcut
  when two superfamily statements are present. This is the dominant failure.
- No gate widened; one decisive failure stops the data-only line per pre-registration.

## Fallback (pre-registered in FALLBACK_DECISION_PLAN.md, before this result)
Run the string-disjoint probe with its row-split positive control on this checkpoint to choose:
- H0 still → comparison-structure intervention (needs documented rationale + owner direction);
- H1 now → decision-path intervention;
- control fails → instrument problem, conclude nothing.

No further seeds of this design. No promotion.
