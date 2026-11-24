# Span location via token-embedding matching — RESULT (2026-11-24)

Pre-registered hypothesis in `CROSS_DOMAIN_SPAN_INSPIRATION.md` (airplane geometry / stealth
signature): use the base's raw token embeddings as keys/query, not hidden-state projections.
Byte-only held words (all ids 4..259, trained as inputs), frozen base, scratch only.

## Result: first test FAIL, but with a diagnosed cause and a big improvement found
- Raw embedding dot product: start ≈ 0.185, control ≈ 0.205 (all 3 seeds) — FAIL.
- Debug: the match FINDS the correct token ID (argmax id = target id), but duplicate token IDs
  share one embedding, so it cannot disambiguate WHICH occurrence, and raw magnitude creates ties
  with unrelated frequent tokens. E.g. target id 126 appeared at two positions with equal score.
- Cosine-normalized embeddings (removes magnitude bias): start 0.785, exact 0.785 on 200 items —
  a large improvement toward the 0.95 bar (from 0.14). This is a measured, principled gain.

## Honest status
The mechanism partially works: selecting a token by identity via cosine geometry is real. Remaining
gap to 0.95 is disambiguation of repeated tokens and using the whole multi-token target, not just
its first token. No gate was widened; the pre-registered bar stays 0.95. No promotion, no lineage.

## Next (design, NOT run)
Use the full target token sequence for matching: score each candidate start position by the cosine
similarity of the ENTIRE target sequence against the passage window at that position (sum/mean of
per-token cosines), with a length prior. This should disambiguate repeated first tokens. Pre-register
with the same fixed bar (start ≥0.95, held exact ≥0.95, control <0.20, 3 seeds). If it passes,
unmarked-span location works by geometry; then integrate as a second adapter pathway. Accepted
`c91a3c2d…` stays protected.
