# Pre-registered: word-embedding query scoring for the superfamily bridge (2026-11-24)

Status: **pre-registered, about to test.** Diagnostic (`INFERENCE_QUERY_RESULT.md` update) showed the
whole-question final-position summary is dominated by generic tokens: raw cosine "Which is a plant?"
argmaxed at 'tool' (0.526 vs tree 0.452), and animal's mammal margin was razor-thin (0.521 vs tool
0.526). The trained projection fixed plant/artifact but animal failed (0.0–0.48).

## Hypothesis
Score each statement by the SUPERFAMILY WORD's own embedding (not the whole question summary),
compared to the CATEGORY word's embedding. This removes generic-token domination. Earlier measured
word-level cosines: mammal→animal 0.752, tree→plant 0.840, tool→artifact 0.853 — all positive and
distinctive, unlike the summary-level confusion.

## Design (read-only, no training, no new params)
- Query = mean normalized embedding of superfamily word tokens (animal/plant/artifact).
- Each statement = mean normalized embedding of its category word (mammal/tree/tool).
- Score = cosine(query, statement); argmax → answer word; emit via verified readout.
- Held nonce words, held question phrasing (word is still given, so this tests the RELATION bridge
  at the embedding level, not question understanding). Shuffled-statement null, 3 seeds.

## FIXED gates (pre-registered)
- exact ≥0.95, 3 seeds; per-superfamily ≥0.95; shuffled null ≤0.38 (3-way chance 0.333+margin).
- ALL pass → the relation bridge works at the word-embedding level (no training needed); this
  isolates whether the earlier failure was the projection or the summary. Fail → record negative.
- No promotion, no lineage change, base `c91a3c2d…` frozen.
