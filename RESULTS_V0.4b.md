# Mentra V0.4b — Adaptive versus fixed curriculum

**Status:** Experimental research only. V0.3 remains the official student checkpoint.

## Objective

Measure whether a diagnostic teacher choosing a weak skill improves transfer to unseen question wording over fixed alternation under comparable training budgets.

## Protocol

- Both arms begin from the same V0.3 student weights, a 254,592-parameter Transformer with byte-level tokenization and a 64-byte context.
- 72 training, 12 validation and 12 final-test **source sentences**, with actor/action vocab and grammar shared. Separate **question wordings**: five training, two validation, two final test per skill.
- Fixed curriculum alternates Who?/Action? every 80-step cycle; adaptive selects the weakest validation skill and balances ties.
- Four 80-step cycles = 320 updates per model; batch 12, AdamW learning rate 0.0004, training seed 11, CPU.
- 70% current skill, 20% rehearsal and 10% prior language replay steps.
- Select a checkpoint only on **validation performance** if original formats remain >=75% accurate per skill and language validation loss increases by no more than 0.15.
- Evaluate final question-wording test only after checkpoints have been selected.
- Same gradient-step budget is **not identical measured training tokens or computation**.

## Observed results

| Student | Unseen wording | Original wording | Language validation loss |
|---|---:|---:|---:|
| Untouched V0.3 | 5/45 (11.1%) | **23/24** | 0.30487 |
| Fixed curriculum | 13/45 (28.9%) | 24/24 | 0.27260 |
| Adaptive curriculum | 14/45 (31.1%) | 24/24 | 0.25358 |

Both trained models selected step 320; final validation on unseen wording variants was 36/48 (75%). The difference between adaptive and fixed is one correct test answer and **cannot justify a superiority claim**.

The final 45 prompt instances are correlated with 12 underlying test source sentences. Certain long action answers exceed the 64-byte context and are excluded. Note that the original V0.3 checkpoint is **23/24** on this particular saved evaluation; a previous narrative incorrectly claimed 24/24.

## Reproduction

~~~bash
python -m mentra.compare_curricula --cycles 4 --steps-per-cycle 80 --batch-size 12 --threads 2
~~~

This writes report \`reports/compare_v0.4b.json\` and checkpoints \`checkpoints/mentra-v0.4b-{fixed,adaptive}.pt\` (excluded from Git). The test suite for this experiment adds five tests; V0.4c adds four more.

## Decision

Preserve both research checkpoints; keep V0.3 official. Proceed to out-of-vocabulary actor/action stress audit and transfer-to-new-structure testing. Do not use this final set as a further model-selection criterion.
