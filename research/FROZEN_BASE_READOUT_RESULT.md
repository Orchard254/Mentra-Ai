# Frozen-base readout RESULT (2026-11-24)

Design refinement in `READOUT_INTEGRATION_PLAN.md` (Rule 3). Hypothesis: since the validated
readout's keys are pure position embeddings, its query only needs the SEP summary from the base —
so the accepted model can be FROZEN and only the small readout trained. Scratch only, temp dir,
accepted student `c91a3c2d…` untouched, no checkpoint/ledger change.

## Result: ALL PASS — 3/3 seeds, ~4 s each
| Seed | train | held | control | wall |
|---|---:|---:|---:|---:|
| 4321 | 1.000 | 1.000 | 0.00 | 3.9s |
| 777 | 1.000 | 1.000 | 0.00 | 4.0s |
| 999 | 1.000 | 1.000 | 0.00 | 4.6s |

Held samples exact, e.g. `wxpmonwut → [123,124,116,1200,123,2502]` (ID 1200 never seen as input).

## Why this is the best design (evidence + Rules 1/3/5/6)
- **Zero forgetting by construction:** base weights are never trained — every accepted skill's
  weights are bit-identical to `c91a3c2d…`; no rehearsal mix, no 3-seed base retraining needed.
- **Cheap:** summaries precomputed once from the frozen base; fitting ~260k readout params takes
  seconds, not the ~2 h of the original joint plan.
- **Strict-schema safe:** `state['model']` (LanguageModel state_dict) is unchanged, so
  `restore_model(strict=True)` and `weights_digest` stay valid; readout tensors are a separate
  sidecar key. This is the smallest change the evidence supports.
- Consistent with the full joint result (`POINTER_V4_RESULT.md`, `READOUT_VALIDATION_RESULT.md`):
  the base's contribution was not needed for the copy operation — position addressing alone works.

## What it does NOT establish (milestone ≠ goal)
Still scratch: readout alone with a COPY cue, not integrated into a checkpoint, not run through the
project's `sample()`/ledger path, and it copies a marked span rather than composing novel sentences.
No new capability is claimed for the accepted student yet.

## Next (to pre-register, not yet done)
Concrete integration check: how readout tensors are stored/loaded beside the unchanged base, and how
inference uses the opt-in COPY cue through the real `sample()` path. Verify: (a) base weights digest
identical to parent, (b) all accepted skills unchanged, (c) novel-word copy via readout ≥0.95 on a
sealed exam. Only then consider recording the readout as an artifact. No lineage/promotion from a
research result alone.
