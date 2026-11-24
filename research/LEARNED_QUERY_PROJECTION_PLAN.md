# Pre-registered: learned query projection on frozen base (2026-11-24)

Status: **pre-registered, NOT RUN.** Follows three diagnosed failures of raw-embedding query
retrieval (`QUERY_VARIANTS_FINAL.md`): category BPE merges share near-identical embeddings (0.638
cosine for all three), so raw geometry cannot drive question→span selection. Accepted `c91a3c2d…`
frozen, scratch only, no promotion.

## Hypothesis
A small LEARNED projection maps a question's hidden representation to a query vector that selects
the correct statement window, even though raw category-token embeddings are nearly identical. This
is the genuine "learned query" capability — a trained mapping, not a literal cue.

## Design (smallest change, zero forgetting by construction)
- Freeze the accepted base; precompute per-word statement hidden states h(x) for training passages.
- Train a small linear projection W: query = W · summary(question), scored by cosine against window
  hidden states; loss = cross-entropy over candidate statement positions.
- Data: (question "which is a {cat}?", passage of 3 nonce words each with category statement) pairs
  with disjoint held-out nonce words and held-out QUESTION phrasings; repeated-category distractors.
- Emit the selected word span via the verified readout (direct token IDs). Base never trained →
  all prior skills unchanged.
- Controls: shuffled-passage null, constant-position base rate, held question forms.

## FIXED gates (pre-registered, before running)
- retrieval exact ≥0.95, 3 seeds; held question forms ≥0.90; repeated distractors ≥0.95.
- shuffled null <0.20; term 1.0; default inference unchanged; base SHA unchanged.
- ALL pass → learned-query retrieval demonstrated in scratch; design a proper adapter (no promotion).
- Fail → record negative, debug. No gate widening.

## Cost
~3 × 5 min = 15 min CPU scratch (small projection, precomputed summaries). No hosted CI.
