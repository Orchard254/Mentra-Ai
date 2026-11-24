# Integrated retrieval + readout adapter — RESULT (2026-11-24)

Pre-registered in `INTEGRATED_RETRIEVAL_ADAPTER_PLAN.md`. Added to the inference domain's owned
`language.py`: `retrieve_and_copy` (opt-in `FIND <word> IN:` cue) using full-sequence cosine over
frozen base token embeddings for location + the verified position-addressed readout for emission.
Strict `load_readout` parent/tokenizer checks reused. Base checkpoint `c91a3c2d…` frozen/unchanged;
adapter separate; no promotion.

## Result: ALL fixed gates pass — 3/3 seeds
| Seed | exact | lengths {3,4,5,6} | shuffled null | default inference | termination |
|---|---:|---|---:|---|---:|
| 4321 | 1.000 | all 1.0 | 0.008 | identical | 1.0 |
| 777 | 1.000 | all 1.0 | 0.000 | identical | 1.0 |
| 999 | 1.000 | all 1.0 | 0.017 | identical | 1.0 |

Base SHA unchanged; parent/tokenizer hashes verified against actual model/tokenizer. Full suite
**322 passed** (added `retrieve_and_copy` delegation test). Raw result:
`research/INTEGRATED_ADAPTER_RESULT.json`.

## Two harness bugs found and fixed (Rule 6, evidence before result)
1. Re-encoding passage **text** merges tokens across word boundaries (e.g. `nxls xyz` → 264),
   destroying the target's exact ID sequence → exact fell to ~0.4. Fix: the API requires explicit
   `passage_ids` (token IDs), not text. This is an honest API limitation, documented below.
2. Shuffling **words** preserves the target's contiguous token sequence → null stayed 1.0. Fix:
   shuffle individual tokens for the null → 0.0–0.017.

## Honest scope / limitations
- `passage_ids` must be supplied by the caller — this is NOT yet a pure natural-language text
  interface; re-encoding text is unsafe with byte-BPE. A safe text→ID path is the next design.
- It copies a cued span from a token-ID passage; it does not choose what to answer, reason, or
  understand language. Default inference is unchanged and the adapter remains opt-in and separate.
- Not promoted into the ledger; no checkpoint change. A milestone, not the goal.

## Next justified step (design before code)
Solve the text→ID boundary: find a way to tokenize natural-language passages into stable IDs that
preserve span boundaries (e.g. delimiter tokens isolated from merges, or per-token encoding of
whitespace-separated units), then re-run these fixed gates on real text input. Keep base frozen.
