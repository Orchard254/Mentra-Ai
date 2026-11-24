# Pointer v3 design — force generalization by construction (2026-11-24, NOT RUN)

Status: **design only.** Accepted student `c91a3c2d…` protected; scratch, no lineage.

## Why a new design (Rule 1 + 3 + 5)
v2 removed exposure bias yet train=1.0 / held=0.00: the pointer MEMORIZED 6000 fixed strings from
a 260-token pool. My exposure-bias hypothesis failed a falsification — retracted. The reason for
failure is now known: the test let the student memorize instead of requiring a general read rule.
Per Rule 3, choose the best design, not a patch; per Rule 5, reason from other fields.

## Cross-domain principle
Chemistry: a bond forms between specific atoms, but a CATALYST works for any molecule of a class —
its action is independent of identity. Biology: an enzyme (tRNA) reads a codon by STRUCTURE, not by
having seen that exact codon before. Mathematics: learn an operator `read(i)` that is equivariant
to token identity — the answer must not depend on WHICH tokens were memorized.

## Design that forces the operator (smallest change)
1. **Split by TOKEN, not by string.** TRAIN tokens = ids 101..255 (155 tokens); HELD tokens =
   256..359 (104 tokens), disjoint. Training strings contain ONLY train tokens; exam strings ONLY
   held tokens. The pointer cannot memorize the answer tokens — it has never seen them.
2. **Vary operands maximally:** each training step samples fresh random strings (no fixed 6000-set
   repeated), so no string repeats across steps. With only 155 train tokens and length 6, the
   space is huge, so repetition is avoided → the only learnable rule is "emit the i-th source token."
3. **Keep v2's good mechanism:** one-pass read, keys from prompt (last 2 layers), explicit step
   coordinate. Generation independent of emitted tokens. No new architecture beyond the pointer.
4. **Controls:** constant-position predictor (always source position 2) must fail; teacher-forced
   per-step accuracy reported; both train-token and held-token exact reported every N steps.

## FIXED bar (pre-registered)
- held-token exact ≥0.95 on ALL 3 seeds AND train-token exact ≥0.95 (diagnostic)
- constant-position control < 0.20
- If ALL pass → mechanism robust; THEN scope a lineage decision with owner direction.
- Otherwise → record negative, keep `c91a3c2d…`, no lineage. No post-hoc tweaks.

## Cost
~3 × 5 min = ~15 min CPU scratch, read-only. Negatives preserved.
