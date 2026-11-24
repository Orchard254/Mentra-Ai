# Pre-registered: combined selector + readout (2026-11-24, NOT RUN)

Status: **design only.** Accepted student `c91a3c2d…` protected; adapter separate; scratch test,
no promotion. Two verified pieces exist but are separate:
- Selector: full-sequence cosine over frozen base embeddings finds a nonce span in an UNMARKED
  passage — 3/3 seeds, start 1.0, shuffled null <0.005 (`SPAN_LOCATION_CONTROLLED_RESULT.md`).
- Readout: position-addressed copy emits held-out token IDs from a MARKED source — all gates pass
  (`READOUT_ADAPTER_RESULT.md`), with a strict loader verified through the full inference path.

## Hypothesis
Combining them — selector locates the span by content, readout emits its token IDs — gives the
capability neither has alone: read an unfamiliar word from an unmarked passage and write it in the
answer. Both use the SAME frozen base embeddings, so no new training is needed for the selector;
the readout artifact already exists.

## Design (smallest change)
- Passage = several nonce words; cue = the target word's surface form (NOT its position).
- Selector: for each candidate window, mean cosine of the cued token sequence against the window;
  argmax → start index.
- Readout: feed the selected span as the source to `copy_with_readout` (via the real
  `load_readout` with mandatory parent/tokenizer checks) → emitted token IDs.
- Report full answer exact (located span copied) vs gold.

## FIXED gates (pre-registered)
- Held-word exact ≥0.95 on ALL 3 seeds; per-token ≥0.95.
- Shuffled-passage null <0.20 (content-based, not positional).
- Constant-position control <0.30.
- Compatibility: adapter parent/tokenizer verified against actual model; base checkpoint SHA unchanged.
- Termination 1.000.
- ALL pass → capability demonstrated in scratch; THEN design a proper adapter integration with
  fixed retention gates (no promotion from research). Fail → record negative, debug the reason.

## Honest boundary
Still scratch and separate from the ledger student. Copies a cued span; does not choose WHAT to
answer or reason about the passage. A milestone, not the goal. Accepted student stays protected.
