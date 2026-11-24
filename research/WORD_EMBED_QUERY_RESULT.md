# Word-embedding query scoring — RESULT (2026-11-24)

Pre-registered in `WORD_EMBED_QUERY_PLAN.md`: score statements by the superfamily word's own
embedding (not whole-question summary). Read-only, no training. Fixed gates exact≥0.95/per-sup≥0.95/
shuffled≤0.38, 3 seeds. Scratch, base frozen, no promotion.

## Result: FAIL — 0/3 seeds
| Seed | exact | animal | plant | artifact | shuffled |
|---|---:|---:|---:|---:|---:|
| 4321 | 0.367 | 0.0 | 0.0 | 1.0 | 0.367 |
| 777 | 0.307 | 0.0 | 0.0 | 1.0 | 0.307 |
| 999 | 0.313 | 0.0 | 0.0 | 1.0 | 0.313 |

## Honest reading
The word-embedding query fixed ONLY artifact (1.0); animal and plant now fail completely. This is
WORSE than the trained projection (which got plant 1.0, artifact 0.93–0.97, animal 0.0–0.48).
So raw word embeddings cannot rank mammal→animal or tree→plant relations — the earlier per-token
cosines (mammal→animal 0.752, tree→plant 0.840) were not discriminative relative to distractors.
The hypothesis ("word embeddings fix the generic-summary confusion") is FALSIFIED.

## What this means
The trained projection remains the best mechanism for the relation bridge (partial: plant/artifact).
No gate widened, no promotion, base `c91a3c2d…` frozen. Question-driven retrieval remains partial
and unpassed. Next work should NOT retry raw embeddings; it should either improve the projection's
animal relation with a better negative/contrast design, or step back to the objective's honest
boundary (closed-set learning + literal-cue retrieval are what is demonstrated).
Milestone ≠ goal.
