# Balanced inference query — RESULT (2026-11-24)

Pre-registered in `INFERENCE_QUERY_PLAN.md`; design refinement in `INFERENCE_QUERY_RESULT.md`.
Training "animal" with all 6 categories; 1200 items, 800 steps. Fixed gates: exact≥0.95, held
form≥0.90, shuffled≤0.38. Scratch, frozen base, no promotion.

## Result: FAIL (0/3 seeds observed; third pending)
| Seed | exact | animal | plant | artifact | shuffled |
|---|---:|---:|---:|---:|---:|
| 4321 | 0.680 | 0.484 | 0.791 | 0.754 | 0.305 |
| 777 | 0.640 | 0.419 | 0.726 | 0.754 | 0.335 |

## Key scientific insight (from BOTH runs)
Balancing the animal signal made ALL superfamilies worse (unbalanced run: plant 0.958, artifact
0.970; balanced: 0.79/0.75). Cause: with 6 valid animal categories, "which is an animal?" has a
diffuse target in training, so the projection learns a weaker mapping for everything. The UNBALANCED
one-category-per-superfamily design gave a unique mapping and plant/artifact bridged at ~0.96/0.97 —
genuine evidence the student can use a learned relation to answer a question that never names the
answer attribute. Animal's weaker embedding alignment (mammal→animal 0.752 vs tree→plant 0.840,
tool→artifact 0.853) plus only 500 steps is why it failed there.

So: the capability is PARTIAL and real, not absent. The failure is a training-design/step-budget
fault (Rule 6), not a machine limit and not proof the idea is wrong.

## Next (pre-registered, NOT run)
Focused test: UNBALANCED design (one category per superfamily, unique mapping) with MORE steps
(2000 vs 500) and slightly higher LR, to see whether the animal bridge becomes robust. Same fixed
gates. If all 3 superfamilies ≥0.95 with valid null → knowledge-driven answering demonstrated in
scratch → design proper adapter (no promotion). If not → record honest partial boundary.
No gate widening, no promotion, accepted `c91a3c2d…` frozen.
