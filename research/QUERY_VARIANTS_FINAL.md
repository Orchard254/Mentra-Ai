# Question-driven retrieval variants — FINAL honest record (2026-11-24)

Pre-registered in `LEARNABLE_QUERY_FALSIFICATION_PLAN.md`. Frozen `c91a3c2d…`, scratch, no promotion.

## Results
| Variant | Mechanism | exact | verdict |
|---|---|---:|---|
| Original (`LEARNABLE_QUERY_RESULT.md`) | question tokens vs word window | 0.0 | FAIL — function-word saturation |
| A1 (`query_variant_a.py`) | content query vs word window | 0.0 | FAIL — category token in adjacent statement, not word |
| A2 (`query_variant_a2.py`) | content query vs statement window | ~0.33 | FAIL — chance over 3 statements |

## Root cause (measured, Rule 6 — a reason exists, not a machine limit)
A2's scores: target statement full-mean 0.78 vs distractors 0.69/0.66 (some signal), BUT the
category TOKEN itself scores 0.638 cosine with the query for ALL three categories — the category
words `mammal`/`bird`/`amphibian` are BPE merges sharing most sub-tokens (e.g. 113,314,113,293), so
their frozen embeddings are nearly identical. The selector cannot reliably tell which category a
statement asserts from the frozen embedding geometry alone. This is why exact ≈ chance (0.33) and
shuffled ≈ exact: the signal is too weak to rank statements.

## What stands / does not
- Literal-cue retrieval (`TEXT_INTERFACE_RESULT.md`) remains valid — it uses a cued word's own exact
  token sequence, which is distinctive even with shared sub-tokens.
- Question-driven retrieval is NOT demonstrated. Three attempts, each with a measured reason.
  No gate widened, no promotion, accepted student `c91a3c2d…` frozen.

## Next justified step (design before code)
A LEARNED query/relation projection (Variant B) is now the supported hypothesis: the raw embedding
geometry cannot separate these category tokens, so a small trained projection on the frozen base
could. Pre-register with a proper shuffled null and held-out question forms. Do not treat any of the
failed variants as evidence of a ceiling. Milestone ≠ goal.
