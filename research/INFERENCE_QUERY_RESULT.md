# Inference-based query (superfamily bridge) — RESULT (2026-11-24)

Pre-registered in `INFERENCE_QUERY_PLAN.md`. Frozen `c91a3c2d…`, small learned projection, question
uses SUPERFAMILY word (never in passage) requiring category→superfamily bridge. Chance-correct null.
Scratch, no promotion.

## Result: FAIL — 0/3 seeds pass the exact ≥0.95 gate
| Seed | exact | held question form | shuffled null (≤0.38) |
|---|---:|---:|---:|
| 4321 | 0.673 | 0.673 | 0.300 |
| 777 | 0.673 | 0.673 | 0.320 |
| 999 | 0.653 | 0.653 | 0.260 |

## Diagnosis (measured, Rule 6 — a reason exists)
Per-superfamily accuracy (debug, seed 4321):
- plant 92/96 = 0.958, artifact 98/101 = 0.970 — the projection BRIDGES these learned relations.
- animal 14/103 = 0.136 — systematic failure for "Which is an animal?" given "w is a mammal."

Embedding cosine mammal→animal 0.752 vs tree→plant 0.840, tool→artifact 0.853 — the animal
relation is representable but the learned projection failed to map it. Possible cause: all 6 animal
categories collapse to one superfamily, so the training signal for "animal" is diffuse/ambiguous
(mammal/bird/fish/reptile/insect/amphibian all → animal), while plant/artifact have few categories.
This is a design/data-imbalance fault, not a machine limit.

## What stands / does not
- The projection CAN use a learned category→superfamily relation to answer a question that never
  names the answer attribute — for plant and artifact (0.958/0.970). This is genuine inference-driven
  retrieval in scratch, partially demonstrated.
- Formal gate FAILS (animal drags exact to 0.67); no promotion, no gate widening, no lineage change.
  Accepted `c91a3c2d…` frozen; adapter separate.

## Next (design before code, NOT run)
Balance the training signal for "animal" (use all 6 animal categories, not just mammal) and re-run
the SAME fixed gates. If all three superfamilies reach ≥0.95 with a valid null, inference-driven
query selection is demonstrated; THEN design a proper adapter. Fail → debug. Milestone ≠ goal.
