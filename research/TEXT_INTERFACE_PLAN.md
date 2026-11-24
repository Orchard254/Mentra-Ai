# Pre-registered: safe text→IDs interface for the retrieval adapter (2026-11-24)

Status: **pre-registered, about to implement.** Fixes the honest limitation in
`INTEGRATED_ADAPTER_RESULT.md`: `retrieve_and_copy` required caller-supplied `passage_ids` because
whole-text BPE encoding merges across word boundaries and destroys spans (verified: "abc nxls xyz"
naive encode loses `nxls`'s contiguous IDs).

## Fix (verified statically before coding)
Encode each whitespace-separated word INDEPENDENTLY, then join with the space token ID (36).
Check: naive `"abc nxls xyz qwer"` → no contiguous `nxls` IDs; per-word+space → `nxls` IDs intact.

## Implementation (owned file, smallest change)
Add `safe_passage_ids(tokenizer, text) -> list[int]` to `src/mentra/inference/language.py`:
split on whitespace, encode each word separately, insert the space token ID between words.
Update `retrieve_and_copy` to use it when `passage_ids` is None (with an explicit, documented
contract: whitespace-separated tokens only; punctuation attached to a word is part of that word's
encoding). Keep `passage_ids` override for callers that already have exact IDs.

## FIXED gates (pre-registered, unchanged from the integration plan)
- retrieval exact ≥0.95, 3 seeds; lengths {3,4,5,6} each ≥0.95; repeated distractors ≥0.95.
- shuffled null <0.20 (shuffle individual tokens); const vs measured base rate.
- termination 1.0; default inference identical; base SHA unchanged; adapter checks strict.
- ALL pass → a genuine text-input capability; still separate, opt-in, no promotion.
- Fail → record negative, debug. No gate widening.

## Honest boundary
Whitespace-separated nonce words, not full natural sentences yet. Still copies a cued span; does not
choose what to answer or reason. Milestone ≠ goal. Accepted `c91a3c2d…` stays frozen.
