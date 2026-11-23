# Pre-registered: restore abstention rehearsal in category lesson (2026-11-24)

Status: **pre-registered, NOT RUN.** Goal: keep the v2 category gain while eliminating the
abstention regression, so ≥2 of 3 seeds pass the fixed gates. No architecture/scale/lineage change.

## Diagnosis (confirmed, with evidence)
- v2 fixed the target (held-template 0.975–0.994, sealed no-recall 0.9917) but abstention regressed
  on 2/3 seeds (0.925/0.9417 vs parent 0.975 on the same exam).
- Item-level (`CATEGORY_V2_RESULT.md` + local check): ALL extra misses are in the **unanswerable
  "I do not know."** class — systematic over-answering, not random noise. Parent and seed 27182
  miss the same 3 items; failing seeds miss 7/9.
- Cause: v2 used 600 abstain rows vs the accepted uncertainty lesson's 3000, against 3900 category
  + 4000 two-fact rows; the trainer's 15% replay path is bypassed (`replay_ids=()`), so rows are
  sampled uniformly and abstention is ~5.4% of the pool. Literature: rehearsal volume/selection
  for the vulnerable skill matters, but reallocate within budget rather than inflating.

## Minimal fix (single change)
`scripts/category_relation_lesson.py`: `abst_items` loop `< 300` → `< 1500` (600 → 3000 rows),
restoring the accepted lesson's abstention volume with 1:1 answerable/unanswerable contrast.
Keep everything else (v2 category data, gates, frozen exam) unchanged.

## FIXED gates (unchanged)
New-skill: sealed exact ≥0.95 + yes/no recall ≥0.95; held-template ≥0.90; termination 1.0.
Retention: agent/patient/twofact/abstain/facts each ≥0.95; letter Δ≤+0.40. Parent `98cec6c3…`.
Seed robustness: ≥2 of 3 seeds (27182, 16180, 43219) pass ALL gates.

## Decision rule (fixed now)
- ≥2 of 3 pass → promote best passing seed via ledger with immutable hashes, re-verify all skills.
- <2 of 3 pass → keep `98cec6c3…`, record negative, STOP. No gate widening or cherry-picking.

## Cost / notification
Cheap single-seed test FIRST (seed 16180, the clear regressor; 2800 steps, ~39 min CPU) — this is
an EXPENSIVE in-lineage run; owner already said "find ways" and previously approved continuation,
but I will notify before launch. If the single seed passes with abstain ≥0.95 AND category gates,
run the other two seeds (~78 min). If it fails, record and stop — no further runs.
No hosted CI. Accepted student protected; `--no-ledger` until final decision.
