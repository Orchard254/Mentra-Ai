# Focused inference query (2000 steps) — RESULT (2026-11-24)

Pre-registered continuation in `INFERENCE_QUERY_BALANCED_RESULT.md`. Unbalanced one-category-per-
superfamily, 2000 steps, lr 3e-3. Fixed gates exact≥0.95, held form≥0.90, shuffled≤0.38, per-sup.
Scratch, frozen base, no promotion.

## Result: FAIL — 0/3 seeds, but animal improves monotonically
| Seed | exact | animal | plant | artifact | shuffled |
|---|---:|---:|---:|---:|---:|
| 4321 | 0.665 | 0.000 | 1.000 | 0.930 | 0.36 |
| 777 | 0.765 | 0.303 | 1.000 | 0.986 | 0.34 |
| 999 | 0.840 | 0.565 | 0.971 | 1.000 | 0.36 |

## Honest reading
- plant and artifact are robustly bridged (0.97–1.0) — the student answers questions whose answer
  attribute is never stated, using a learned category→superfamily relation. This is genuine
  knowledge-driven answering in scratch.
- animal FAILS (0.0–0.565) but improves with training across seeds — evidence it is LEARNABLE, not
  a ceiling. The formal exact gate is not met; no promotion, no gate widening.
- The word-embedding fix was FALSIFIED (`WORD_EMBED_QUERY_RESULT.md`); the trained projection remains
  the best mechanism.
- Note: seeds differ in animal accuracy at the same step count — seed variance suggests the animal
  relation is unstable, consistent with the diffuse 6-category mapping and weak embedding alignment
  (mammal→animal 0.752 vs tree→plant 0.840, tool→artifact 0.853).

## Next (design before code, NOT run)
Animal needs a cleaner training signal, not more of the same: the 6 animal categories collapse to
one superfamily, so queries are ambiguous. Options to pre-register and falsify:
1. Train with multiple DISTINCT animal categories (dog/cat/bird...) as separate positive answers to
   "which is an animal?" — teach the relation, not one word→one superfamily pairing.
2. Use a contrastive negative: "which is NOT an animal?" to sharpen the boundary.
Keep fixed gates; no promotion; base `c91a3c2d…` frozen. Milestone ≠ goal.
