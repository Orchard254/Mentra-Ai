# Pre-registered: two falsifications of question-driven retrieval (2026-11-24)

Status: **pre-registered, NOT RUN.** Follows the diagnosed failure in `LEARNABLE_QUERY_RESULT.md`
(function words `is/a` saturated cosine at 1.0 for non-target spans). Accepted `c91a3c2d…` frozen;
scratch only; no promotion.

## Variant A — function-word exclusion (no training, cheapest)
Build the question query from CONTENT tokens only (category word, e.g. `mammal`), excluding
`which/is/a/?`. Score candidate windows by mean cosine of that content query against the window's
token embeddings. Caveat recorded: this is close to the literal-cue case, so a pass is weak evidence
of "learned query" — it still uses a given content word, not a learned mapping from question form.
Bar: exact ≥0.95, shuffled <0.20, 3 seeds.

## Variant B — learned query projection (small adapter on frozen base)
Train a small linear projection `q = W @ question_summary` (question encoded by the frozen base)
so the query is a LEARNED representation, not raw token embeddings. Train on (question, answer-span)
pairs with the frozen base; score windows by cosine of `q` against window embeddings; emit via the
verified readout. Zero forgetting by construction (base frozen). This is the genuine hypothesis.
Bar: exact ≥0.95, held-out question forms ≥0.90, shuffled <0.20, 3 seeds, retention n/a (scratch).

## Decision rule (fixed now)
- A passes but B fails → only literal-content cue works; do NOT claim learned-query retrieval.
- B passes (with shuffled null) → question-driven retrieval demonstrated in scratch; THEN design a
  proper adapter with fixed gates and no promotion.
- Both fail → record negatives, debug. No gate widening.

## Cost
A: minutes (read-only). B: small projection fit on CPU (~5-10 min). No hosted CI. Base stays frozen.
