# Question-driven retrieval — RESULT (2026-11-24): FAIL, diagnosed

Pre-registered in `LEARNABLE_QUERY_RETRIEVAL_PLAN.md`. Scratch, frozen `c91a3c2d…`, no promotion.

## Result: FAIL — 0/3 seeds
Question "Which is a {category}?" driving the frozen-embedding selector: exact 0.0, shuffled 0.0.

## Cause (evidence, Rule 6 — a reason exists)
The question and every passage sentence share the tokens `is` (397) and `a` (101). Scoring each
candidate span by mean/max cosine against question-token embeddings saturates at 1.0 for the
non-target "is a" windows (measured: windows `[397,36,101,36]` and `[113,314,113,293]` both scored
1.0). The selector therefore cannot distinguish the target word; this is a query-design fault
(function-word contamination), not a machine limit and not evidence that learned-query retrieval is
impossible.

## What stands / does not
- The literal-cue selector remains valid (`TEXT_INTERFACE_RESULT.md`): when the exact query word is
  supplied, full-sequence cosine locates it. That used the WORD's own token sequence, which no other
  span shares.
- Question-driven selection is NOT demonstrated. The distinctive signal must come from the answer
  word's relation to the question, not from shared function words.

## Next (design before code, NOT run)
Two candidate fixes, each needing its own pre-registration and falsification:
1. **Exclude function words** from the query (`is/a/which`) and score only content tokens, using the
   category word as the query — but that is close to the literal-cue case, so weak.
2. **Learned query projection**: train a small query encoder on (question, answer-span) pairs so the
   query representation is NOT raw token embeddings. This is a genuine new hypothesis; it trains a
   small adapter on the frozen base (zero forgetting by construction), with fixed gates and a
   shuffled null. No promotion from research. Accepted `c91a3c2d…` stays frozen.
