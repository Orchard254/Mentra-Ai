# Pre-registered seed confirmation — category relation (2026-11-23)

Status: **pre-registered; seed 31415 done, 2 more to run.** Owner delegated the decision
("your call, make decision based on what is best for mentra"); chosen path = complete the
pre-registered ≥2-of-3 seed robustness gate rather than discard a real, independently verified
gain or silently widen gates.

## Why
`CATEGORY_RELATION_PLAN.md §4` requires the lesson to pass on ≥2 of 3 seeds. Only seed 31415 ran,
and by the PLAN'S EXACT gates it FAILS (no-recall 0.9273 < 0.95; held-template 0.8734 < 0.90).
The promotion to ledger was therefore premature (see `CATEGORY_RELATION_GOVERNANCE.md`). This
confirmation determines whether the acceptance is legitimate.

## Fixed setup (unchanged from original lesson)
- Training: same script `scripts/category_relation_lesson.py`, 2800 steps, lr 1.5e-4, batch 8,
  answer-masked, CPU, from the EXPLICIT canonical parent `98cec6c3…`
  (`--parent-checkpoint output/uncertainty-guided/step-00003500.pt --no-ledger`).
- Two new seeds: **27182** and **16180** (distinct from 31415; fixed before running).
- Output dirs: `output/category-relation/seed-27182/`, `seed-16180/`. No ledger writes.

## FIXED gates (verbatim from CATEGORY_RELATION_PLAN.md §4, NOT the weaker script checks)
A seed PASSES only if ALL of:
- sealed category: exact ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95
- held-out template: exact ≥ 0.90
- termination 1.000 on all exams
- retention: agent/patient/twofact/abstain/facts each ≥ 0.95
- letter loss delta ≤ +0.40
- parent weights == `98cec6c3…` (verified in script)
- **Overall acceptance: ≥2 of the 3 seeds (31415 + 27182 + 16180) PASS all gates.**

## Decision rule (fixed now, not after seeing results)
- **≥2 of 3 pass** → acceptance legitimate; keep `256c1a51…` (or promote the best passing seed
  if the promoted one, 31415, is not among them), and update governance record.
- **<2 of 3 pass** → roll the ledger back to the canonical parent `98cec6c3…` (the prior accepted
  student), record the negative, and do not promote. The category-relation checkpoint files are
  preserved as research evidence, not accepted weights.
- Either way: no gate widening, no cherry-picking of exams/seeds, preserve all negatives.

## Cost / notification
~38 min wall-clock per seed on local CPU (measured on seed 31415: 2320.81 s), so ~77 min for
two seeds. This is an EXPENSIVE in-lineage curriculum run: owner is notified before launch.
No hosted CI; all local. Accepted student protected until the decision rule triggers.
