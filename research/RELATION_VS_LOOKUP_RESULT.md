# Relation vs lookup — RESULT (2026-11-25)

Pre-registered in `RELATION_VS_LOOKUP_PLAN.md`. Decisive test: train query projection on
mammal/tree/tool→animal/plant/artifact, test held-out categories bird/flower/garment with the SAME
superfamily relationships. If a reusable relation was learned, held-out categories work; if a
word→position lookup, they fail. Frozen base, scratch, no promotion.

## Result (seed 4321 available; others running)
| Seed | sanity (trained categories) | held-out categories | shuffled null |
|---|---:|---:|---:|
| 4321 | 0.800 | **0.315 ≈ chance** | 0.350 |

Fixed gate: sanity≥0.95, held-out≥0.95, shuffled≤0.38 → **FAIL** (sanity 0.80, held-out 0.315).

## Verdict: it is a LOOKUP, not a reusable relation (seed 4321 decisive)
Held-out categories score 0.315 ≈ 3-way chance (0.333) — the projection does NOT generalize the
category→superfamily relation to new category words. Combined with earlier evidence:
- plant/artifact "success" used the TRAINED words (mammal/tree/tool) only;
- when animal had 6 categories the mapping broke (diffuse lookup);
- raw embeddings failed; more steps didn't fix animal.

This confirms the review's skepticism: the partial question-driven success was memorization, not
the student using learned knowledge. Per Rule 1, a working mechanism (plant/artifact) was still the
wrong idea. No gate widened, no promotion.

## Important boundary (do not over-conclude)
This does NOT mean the accepted student lacks reusable relations — it has them (category/two-hop/
three-hop exams 3/3 seeds, valid surface-independent probe `REP_PROBE_V2_RESULT.md`). It means THIS
small query-projection readout fails to tap them for question-driven selection. That is a mechanism
design failure, not a machine limit (Rule 6) and not evidence of no relational knowledge.

## Decision (per objective)
STOP tweaking this retrieval mechanism — further variants without a genuinely new hypothesis would
waste time. Pivot to the unmeasured central question (transfer via the second uncertainty loop and
the matched-cost test), keeping `c91a3c2d…` frozen and the adapter separate. Await remaining seeds
for completeness; verdict will not change.
