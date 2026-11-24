# Pre-registered: strict integration of retrieval + readout into real inference (2026-11-24)

Status: **pre-registered design, NOT RUN, NOT promoted.** Base checkpoint `c91a3c2d…` stays frozen
and byte-identical; capability is a separate, reversible adapter artifact. No ledger change.

## Why (from evidence, not hope)
Two mechanisms are separately verified in scratch with controls:
- **Selector** (`SPAN_LOCATION_CONTROLLED_RESULT.md`): full-sequence cosine over frozen token
  embeddings locates a cued nonce span in an unmarked passage — start/exact 1.0, shuffled ~0.005,
  with duplicate-token distractors, varied contexts, lengths 3–6, 3 seeds.
- **Readout** (`READOUT_ADAPTER_RESULT.md`): position-addressed copy emits never-trained token IDs,
  strict parent/tokenizer checks, full-path verified, 321 tests.
- **Combined** (`SELECTOR_READOUT_COMBINED_RESULT.md`, `COMBINED_VARLEN_RESULT.md`): together they
  emit a cued unfamiliar word (lengths 3–6) from an unmarked passage, 3/3 seeds, shuffled ~0.01,
  default inference unchanged. Note: the combined test's fixed 0.30 constant-position gate was
  flawed (base rate seed-dependent 0.23–0.29); this integration uses the correct null below.

## What to build (smallest change, owned file)
Add to `src/mentra/inference/language.py` (inference domain; `AGENTS.md` layout respected):
- `load_retrieval_adapter(path, *, model, tokenizer)` — strict schema/weights_only/parent/tokenizer
  checks (reuse the verified `load_readout` contract); stores the selector config.
- `retrieve_and_copy(model, tokenizer, prompt, adapter, *, ...)` — opt-in only:
  1. Parse an explicit cue form `FIND <word> IN: <passage>` (text, not marked position).
  2. Selector: encode each candidate window of the passage; mean cosine against the cued token
     sequence over the base's normalized token embeddings; argmax → start.
  3. Readout: feed the selected span's token IDs directly (no text roundtrip — BPE decode→encode
     is not idempotent) to the verified position-addressed readout.
  4. Without the exact cue, delegate to unchanged `sample()`.
  The cue selects a neural pathway; it never supplies a hardcoded answer.

## FIXED gates (pre-registered, before running — do not widen)
| Gate | Threshold |
|---|---|
| Retrieval exact (located + emitted token IDs) on sealed held words | ≥0.95, 3 seeds |
| Variable lengths {3,4,5,6} | each ≥0.95 |
| Repeated target-token distractors | ≥0.95 |
| Shuffled-passage null | <0.20 (THE null; correct control) |
| Constant-position control | compared to MEASURED base rate, not a fixed 0.30 |
| Termination | 1.000 |
| Unchanged default inference (no cue) | byte-identical to `sample()` on accepted-skill prompts |
| Retention: all accepted skills (category/two-hop/three-hop/roles/twofact/abstain/facts) | ≥0.95 each |
| Base checkpoint file SHA & weights digest | unchanged vs `c91a3c2d…` |
| Adapter compatibility | parent + tokenizer hashes verified against actual model/tokenizer |
| Lineage | no ledger write; adapter separate |

## Decision rule (fixed now)
- ALL pass → a verified, reversible capability add-on; record as research artifact. Do NOT promote
  or alter the accepted student from this. Report honestly: it copies a cued span, does not choose
  what to answer or reason. Milestone ≠ goal.
- Any gate fails → keep base and adapter as-is, record negative, fix design. No gate widening.

## Cost
Read-only verification on existing checkpoints + a small adapter file; minutes of CPU. No hosted CI.
