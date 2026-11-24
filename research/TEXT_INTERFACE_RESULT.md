# Safe text→IDs interface for the retrieval adapter — RESULT (2026-11-24)

Pre-registered in `TEXT_INTERFACE_PLAN.md`. Added `safe_passage_ids` to `src/mentra/inference/
language.py`: encode each whitespace-separated word independently and join with the space token ID,
so BPE merges across word boundaries cannot destroy a word's span. `retrieve_and_copy` now accepts
real passage text (or explicit `passage_ids`). Base `c91a3c2d…` frozen, adapter separate.

## Result: ALL fixed gates pass — 3/3 seeds, real text input
| Seed | exact | lengths {3,4,5,6} | shuffled null |
|---|---:|---|---:|
| 4321 | 1.000 | all 1.0 | 0.008 |
| 777 | 1.000 | all 1.0 | 0.000 |
| 999 | 1.000 | all 1.0 | 0.008 |

Default inference byte-identical (no cue); base SHA unchanged; strict parent/tokenizer checks;
full suite **322 passed**. Raw: `research/TEXT_INTERFACE_RESULT.json`.

## Verified problem fixed
Whole-text encode `"abc nxls xyz"` lost `nxls`'s contiguous IDs (merge 264 spanned the boundary);
per-word+space encoding preserved them. This was the honest API limitation in
`INTEGRATED_ADAPTER_RESULT.md` — now closed.

## Honest boundary (still a milestone, not the goal)
- Input is whitespace-separated nonce words in a `FIND <word> IN: <passage>` cue — not arbitrary
  natural sentences with punctuation/semantics yet.
- It copies a cued span; it does not choose WHAT to answer, reason about the passage, or understand
  language. The adapter remains opt-in and separate; no ledger promotion; no checkpoint change.
- Still unmeasured: transfer, uncertainty-driven learning beyond one loop, general reasoning.

## Next justified step
The natural next question is whether the model can CHOOSE the relevant span from a question rather
than being given the query word explicitly (e.g. "which animal was chased?"). That requires the
retrieval signal to be driven by a learned query representation, not a literal word copy — a new
pre-registered hypothesis. Do not widen these gates or promote from research.
