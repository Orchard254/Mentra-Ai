# Fixed-exam rescore of the category-relation checkpoints (2026-11-23)

Read-only. Local audit found that the lesson regenerates its exams per training seed
(`seed+2/+3/+4`), so the original 0/3 result compared different exams. This rescore applies ONE
fixed exam (seed 31415's) to all three checkpoints, using the lesson's own generators and
`detailed_exam`. No training, no ledger, no repo edits.

## Result — failure is REAL, not a seed-confound artifact
| Checkpoint | sealed acc | sealed yes-rec | sealed no-rec | held-template | twohop acc (yes-rec) | Plan gate |
|---|---:|---:|---:|---:|---:|:---:|
| 31415 | 0.9573 | 0.9839 | 0.9273 | 0.8734 | 0.6321 (0.277) | FAIL |
| 27182 | 0.9658 | 0.9677 | **0.9636** | 0.8481 | 0.566 (0.085) | FAIL |
| 16180 | 0.9402 | 0.9839 | 0.8909 | 0.8354 | 0.566 (0.192) | FAIL |

## What this isolates
- **Held-out template generalization is the consistent bottleneck**: 0.835–0.873 in ALL three
  seeds, below the plan's 0.90 gate. This is the single gate every seed fails under a fixed exam.
- Sealed per-class recall is NOT universally broken — seed 27182 passes sealed gates
  (no-recall 0.9636) under the fixed exam. So the sealed failure in the original run was partly
  exam-seed variance; the held-template failure is robust.
- Two-hop remains weak and rejection-heavy (yes-recall 0.085–0.277) across all seeds.

## Implication
The category relation is partially learned (near-perfect in-template, balanced for some seeds)
but does NOT transfer to unseen phrasings. This matches the literature (Patel ACL'22: skewed
template coverage fails despite ~100% random-split accuracy; CFQ: compound divergence predicts
failure; LeCat: verbatim repetition memorizes the base rule without flexible transfer). The fix
must target TEMPLATE COVERAGE / diversity, not more of the same verbatim data.

State: accepted student remains `98cec6c3…` (rollback stands). This result strengthens the
rollback decision and gives a concrete, evidence-backed target for any future attempt.
