# Byte-decomposition answer supervision — pre-registered, not started

Status: **planned, not started**. Written before any candidate is trained. Grounded
in the 7-agent bug hunt (2026-11-21) that corrected the readout-alignment theory.

## Evidence chain (verified, read-only)

1. **Correct token exists and round-trips.** Frozen byte-BPE has all 256 raw bytes
   at IDs 4–259; any UTF-8 word can be emitted as single-byte tokens with no UNK.
   Verified: `moso` → `[113,115,119,115]` decodes exactly to `moso`; canonical
   merge is `[113,515,115]`. (`scripts/byte_k0_ladder.py:3-7`; tokenizer agent probe.)
2. **Failure is a byte-pair substitution at the argmax.** Residual errors are
   `moso→mono`, `giro→timo` — one merged token swapped for a frequent one. The
   correct token has LARGER norm than the winner (1.935 vs 1.831) but lower
   `h·E` (cos 0.168 vs 0.241). (`COPY_MECHANISM.md`, but note the causal-injection
   conclusion there is RETRACTED as confounded — the cos/logit measurement stands.)
3. **The tied head already ranks the correct noun above the patient at 0.79–0.86**
   for unseen nouns at the correct noun position (`READOUT_THEORY.md:30-41`). So
   identity is available; the problem is the full-vocabulary argmax letting a
   frequent token win.
4. **Frequency-crossing causally supports this**: frequent-noun wins 0.33→0.02 and
   accuracy 15%→65% when the common-noun prior is removed (`READOUT_MECHANISM_PLAN.md`).
5. **Prior arms plateau 85–88%** because they teach role selection over merged
   BPE tokens, leaving the frequent-merged-token attractor intact.

## Hypothesis (falsifiable)

If unfamiliar-noun role answers are supervised as **single-byte token sequences**
(the 256 byte IDs), the tied head learns to emit arbitrary byte strings directly,
bypassing the frequent-merged-token attractor. This should raise unseen-noun role
selection above the ~88% plateau toward the 95% gate. No new parameters, no
tokenizer change, no architecture change — a LABEL-ENCODING change only.

## Mechanism (smallest change)

- Modify answer-window construction (or a lesson-local equivalent) so that only
  for the unfamiliar-noun role TRAIN rows, the supervised answer target sequence
  is the single-byte encoding of the noun (IDs 4–259) rather than its canonical
  BPE merge. Decoding still yields the identical noun string, so `exam()` exact
  match is unaffected and the frozen tokenizer is untouched.
- Train from the exact accepted parent `98cec6c3…`, fresh AdamW, 15% replay, full
  rehearsal of all accepted skills, isolated output dir, ledger gates.
- **Governance caution:** editing `src/mentra/data/documents.py` or
  `src/mentra/training/language.py` changes `engine_fingerprint()` and breaks exact
  recovery of old checkpoints. Therefore implement the label-encoding change in a
  POST-PROCESSING step in the lesson script (rewrite target IDs in the built
  Windows) OR use a fingerprint-preserving wrapper — do NOT edit the hashed source
  files. An agent will confirm the exact mechanism before implementation.

## Gates (fixed before any run)

| Check | Bar |
|---|---:|
| Unseen-noun role selection, held-out composed nouns, fresh seed | ≥ 95% |
| All accepted skills (verify, patient, abstain, passages, facts, construction, paragraph, transformations, word classes, greetings, cue-free, G1–G4) | each ≥ 95% |
| Termination | 1.0 on every exam |
| Retention | inside +0.40 |
| Native update, exact parent lineage, accepted student protected | required |

## Decision rule

- Pass → promote via ledger; re-measure the byte-substitution rate on a fresh exam.
- Fail → record negative; the plateau is a capacity/prior limit not fixable by
  label encoding; keep accepted student. Do not widen gates or add parameters.

## Clean-exam requirement (learned from bug hunt)

TRAIN and held-out exams must share NO exact row, and no exam passage may appear
in the probe pool that selects TRAIN. Derive `development_ids` from SURVIVING
(deduped) records and evaluate `exam()` on that same set. Use disjoint noun
combinations AND exclude any probe-pool passage. Pre-registration + gate hashes
recorded before the run.

## Status

Not started. Pre-registered before implementation so gates cannot move after
results. Owner has granted full authorization; engineering safety (lineage,
retention, honest measurement, negatives preserved) still holds. The prior
readout-alignment experiment was RETRACTED and its source edit reverted to
c91cf717; this plan supersedes it.
