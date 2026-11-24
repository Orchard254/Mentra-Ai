# Pre-registered: question-driven (learnable-query) retrieval (2026-11-24)

Status: **pre-registered, NOT RUN.** Accepted `c91a3c2d…` frozen, adapter separate, no promotion.

## Gap
Current `retrieve_and_copy` needs a literal `FIND <word> IN: …` cue — the query word is given, so
the model only locates/emits. The goal needs the query to come from a QUESTION, i.e. a learned
representation that selects the relevant span.

## Hypothesis
The frozen base's embedding geometry can score candidate spans against a QUESTION-derived query
(not a literal word) — e.g. a passage of nonce animals, question "Which one is a mammal?" → select
the span whose category is mammal. If a question-conditioned query can retrieve above chance with a
strong shuffled null, the selector is driven by learned relations, not a copied word.

## Design (smallest change, scratch first)
- Passage: nonce words with known categories (from the accepted taxonomy: mammal/bird/etc.), encoded
  by `safe_passage_ids`.
- Query: a question whose answer is one of the passage words, e.g. "Which is a {category}?".
  Score each candidate window by mean cosine between the question's token embeddings and the
  window's token embeddings (frozen base, same geometry as the verified selector), plus the
  category word as an explicit query token.
- Emit the selected span via the verified readout. NO new training, NO architecture change.
- Controls: shuffled passage (token-level null), constant-position base rate, repeated-category
  distractors, variable answer lengths, per-question held-out nonce entities.

## FIXED gates (pre-registered)
- retrieval exact ≥0.95, 3 seeds; per-category ≥0.95; shuffled null <0.20; const vs base rate.
- Termination 1.0; default inference unchanged; base SHA unchanged; adapter checks strict.
- ALL pass → question-driven retrieval works in scratch; design a proper adapter (no promotion).
- Fail → record negative, debug. No gate widening.

## Cost
Read-only scratch, minutes of CPU. No hosted CI. Keeps `c91a3c2d…` frozen.
