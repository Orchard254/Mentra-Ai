# Comparison teaching: two failed approaches, pause for review

PR #61 merged at a7840fcacf2a4892a9aa21bf82dbd2d80867641c. Original
comparison: 122/128, but inequality 58/64 failed the ≥95% per-class gate.
Follow-up rolled back to the last development-passing copying checkpoint and
continued its weights with a declared optimizer reset and 25% prior practice.

Preregistered alternative: length-three operands, equality balanced with four
negative strata (first, middle, last and all positions different); seed 2917;
disjoint operand pools. Training seed46; budget1200 steps; same model. Public
validation selected step800. Final: 176/256 (68.75%); equality89/128,
inequality87/128. Negative strata: first17/32, middle23/32, last17/32,
all30/32. Copy retention247/256 (96.484375%), earlier checks100%.
Outcome: FAILED, no promotion. Parent preserved. Failed checkpoint stored under
library_file_id libfile_1c9f930cd39481918ca776dc4229f031; exact hash in results.json.

Interpretation: one-position negatives are harder in this run than all-position
negatives. This does not isolate the cause of the original failure: operand
length, split and teaching distribution all changed. Low training loss with
poor unfamiliar-operand accuracy is consistent with memorization or a shortcut;
it is not proof of either mechanism. No architecture conclusion follows.
Balanced labels alone do not remove symbol-frequency/partner-selection biases.
The generator's first eligible partner selection needs a marginal-frequency audit.

Next alternatives for an independent reviewer to select before further training:

1. Isolate single-symbol equality across many token pairs, then explicitly teach
   position-wise equality before combining position results. Compare that scaffold
   with direct whole-string equality at matched all-in costs and retention.
2. Keep two-character operands fixed, balance hard-negative positions, randomize
   eligible partners, audit symbol frequencies and reverse-pair leakage. Use new
   confirmation cases excluding all exposed historical examples and their reversals.
3. Investigate optimization/context representation using matched architecture and
   length controls. An architecture change would require a separate ADR/baseline.

Recommended next diagnostic: single-symbol equality and fixed-length two-symbol
position comparison, using PUBLIC diagnostics only. Freeze new confirmation
questions before a third teaching attempt. Do not tune on either failed exam.

This is an implementation-agent design review, not an independent review. No
third training attempt was run. Original sequential teaching contract and later
K0 remain intact. No broad reasoning, language or efficiency claim is made.

Executed: 52 tests passed; new-module Ruff passed; package build passed. Training
executed1200 steps, 28,800 new and9,600 replay examples; fit loop12.023seconds
excluding data generation, setup, tests and boundary evaluation. Costs include
all steps although selected weights came from step800. One seed. No paid compute.
