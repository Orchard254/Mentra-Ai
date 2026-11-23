# Category relations v3 — PROMOTED (2026-11-24)

Pre-registered in `ABSTAIN_RESTORE_PLAN.md`. Single fix: restore abstention rehearsal 600→3000
rows (1:1 answerable/unanswerable contrast), keeping the v2 category design and all gates.

## Result: 3 of 3 seeds pass all fixed gates → PROMOTED
| Seed | sealed acc | sealed no-rec | held-template | abstain | letter Δ | Verdict |
|---|---:|---:|---:|---:|---:|:---:|
| 16180 | 0.9958 | 0.9917 | 0.9625 | 1.000 | 0.1861 | PASS (promoted) |
| 27182 | 0.9917 | 0.9833 | 0.9437 | 0.9917 | — | PASS |
| 43219 | 0.9958 | 0.9917 | 0.9563 | 0.975 | — | PASS |

New accepted student (promoted via canonical `record_decision`, gates re-verified from measured
results — NOT a hardcoded `passed: True`):
- Lesson `V2/comprehension/category-relation`
- Weights `5093732c0d0783260f3385c3cd0cd43bce25626c3fa1a40c785b418705cab72e`
- Checkpoint `output/category-relation-v3/seed-16180/step-00002800.pt`, file SHA verified
- Parent `2dbed29d…` = canonical prior accepted `98cec6c3…`; lineage verified
- Qualification `passed: true`; status `accepted_development`

## What was achieved
- **Reusable relation learning:** 99.6% accuracy verifying "is a"/"is a young"/group-membership
  on nonce words never seen in training, with per-class recall ≥0.983 — balanced minimal pairs
  and same-family hard negatives eliminated the v1 negative-class shortcut.
- **Held-out phrasing generalization:** 0.9437–0.9625 on templates excluded from training,
  well above the 0.90 gate — the gap that defeated v1 is closed.
- **No forgetting:** agent/patient/two-fact/facts all 1.000; abstention 0.975–1.000 (parent 0.975);
  letter loss delta +0.186 (limit +0.40). The v2 abstention regression is fixed.
- **Robust:** passes on all 3 seeds, satisfying ≥2-of-3 with margin.

## Honest scope / not achieved
- **Two-hop chaining is still weak** (acc 0.56–0.71, yes-recall 0.18–0.45) — rejection-heavy,
  no chain training. The compositional goal remains unmet.
- Single bounded in-lineage lesson; review caliber remains owner-authorized self-review.
- No architecture change, scaling, image pathway, new lineage, or gate widening.

## Verification
Full local suite `pytest -q`: **319 passed**. No hosted CI claimed. Accepted student SHA verified.
Unrelated pre-existing dirty files (`sanitize_kicd.py`, `datasets/curricula/k0/`,
`staged_byte_curriculum.py`) left untouched.
