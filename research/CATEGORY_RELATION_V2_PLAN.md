# Pre-registered rebuilt category-relation lesson (2026-11-23)

Status: **pre-registered, NOT RUN.** Owner approved continuation after 4-agent research
(`RELATION_LEARNING_RESEARCH_SYNTHESIS.md`). Accepted student `98cec6c3…` protected; no ledger
write until gates are confirmed on ≥2 of 3 seeds.

## Why (evidence, condensed)
Fixed-exam rescore (`FIXED_EXAM_RESCORE.md`): held-template accuracy 0.835–0.873 in all 3 seeds
(< 0.90) — negative-class transfer to unseen phrasings. Convergent causes: skewed template
coverage (Patel ACL'22, CFQ, LeCat) and weak/different-category negatives instead of guaranteed
balanced minimal pairs (project's own accepted lessons used 6k–8k paired rows; `TRAINING_METHODOLOGY.md`).

## Design changes (the only ones being made)
1. **Guaranteed minimal pairs**: each draw emits a yes row and a no row with the IDENTICAL passage
   and template; only the queried category word differs. Balanced by construction.
2. **Hard negatives**: wrong category drawn from the same super-family (animals / plants /
   artifacts), not an arbitrary unrelated category.
3. **Cover-balanced template diversity**: 6 trained phrasings each used equally; 2 genuinely
   held-out phrasings (still unseen). Flat frequency, no skew.
4. **Frozen exam**: sealed / held-template / two-hop exams use ONE fixed exam seed for all
   training seeds (the previous bug regenerated exams per seed and confounded comparison).
5. **Larger paired training set** at fixed steps (thousands of paired rows), full rehearsal kept.
6. **Gates enforced in-script and externally**: per-class recall ≥0.95, held-template ≥0.90,
   retention ≥0.95, letter delta ≤0.40, termination 1.0 — NOT the weaker 0.90-recall script gate.

## FIXED gates (unchanged from CATEGORY_RELATION_PLAN.md §4 + frozen exam)
| Gate | Threshold |
|---|---|
| Sealed category (frozen exam, unseen entities) | exact ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95 |
| Held-out template (frozen exam) | exact ≥ 0.90 |
| Termination (all exams) | 1.000 |
| Retention: agent / patient / twofact / abstain / facts | each ≥ 0.95 |
| Letter loss delta | ≤ +0.40 |
| Lineage | parent weights == `98cec6c3…` |
| Seed robustness | ≥ 2 of 3 seeds (27182, 16180, 43219) pass ALL gates |

## Decision rule (fixed now)
- **≥2 of 3 pass** → promote the best passing seed through the ledger with immutable hashes,
  record real cost, re-verify all prior skills.
- **<2 of 3 pass** → keep `98cec6c3…`, record the negative, STOP this line. No gate widening,
  no cherry-picking of seeds/templates/exams.

## Cost / notification
3 seeds × ~38 min ≈ 115 min local CPU. Owner notified and approved ("continue"). No hosted CI.
Pre-flight (data balance, leakage, frozen-exam identity, per-class control) runs before launch,
cheap and read-only. Accepted student protected; no ledger writes until decision rule triggers.
