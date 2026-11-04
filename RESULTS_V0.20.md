# Mentra V0.20 — Matched learning-rate, train-only learning/retention experiment

**Status:** Completed, CPU-only, reproducible engineering research. **No independent structural final evaluation; no official or research checkpoint promotion; no new weights saved.** Official stable V0.3 remains unchanged.

## Question

V0.19 reported that 120 updates at AdamW learning rate 0.00035 produced little novel-format improvement and caused catastrophic losses to prior grammar and first-position order skills, even with balanced rehearsal. Before varying the curriculum again, test whether **learning rate alone** changes the ability to fit the *existing* four-format training task while preserving old skills.

## Frozen protocol and isolation

- `BENCHMARK_V0.20_PROTOCOL.json` was committed on the V0.20 research branch **before running the experiment**. Self-hash: `9e8fcf4a98a778e28363d3e4b627c02c6fb0fbcbfb08301c291c73b04781428b`. Protocol includes the new source code's SHA-256 and preserved input checkpoint's SHA-256.
- Starting checkpoint: unchanged V0.10 contrastive research student, `checkpoints/seed1012/mentra-v0.10-contrastive.pt`, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18` (verified again after experiment).
- Two optimizer seeds, **2020 and 2021**, same model size and initialization. For each seed, both arms replay **identical precomputed training minibatches**, in the same order, with the same gradient clipping (1.0), AdamW optimizer, batch size 16 and **80 CPU updates**. Exactly **48 new-task + 32 old-skill** rehearsal updates per run (60:40), using the balanced per-role rehearsal scheduler.
- Arms differ in **one** dimension: original learning rate `0.00035` versus reduced `0.00010`. Both train on the **four V0.19 training formats** and two V0.17 source event pairs, including the reversed event ordering. Reuse of this disclosed *training* set is intentional for an in-sample diagnostic.
- Measure **16 complete training sentences**, each requiring **all four** generated answers correct, and every historical role-level retention check. Fixed evaluations at steps **0, 40 and 80**; no checkpoint selection from the observed scores and no additional hyperparameter sweep.
- **No V0.19 final or held-out structural validation inference was performed in V0.20.** Those formats are not used for model selection. This cannot support a structural-generalization claim.

## Results: training all-four and prior skill preservation

| Seed | Arm | Step 0, correct /16 | Step 40, correct /16 | Step 80, correct /16 | Strict retention at step 80 |
|---|---|---:|---:|---:|---|
| 2020 | Original LR 0.00035 | 0 | 0 | 0 | **FAIL** |
| 2020 | Reduced LR 0.00010 | 0 | **12** | **13** | **PASS** |
| 2021 | Original LR 0.00035 | 0 | 0 | **4** | **FAIL** |
| 2021 | Reduced LR 0.00010 | 0 | **10** | **13** | **PASS** |

The reduced-rate arm in seed 2020 failed the role-specific gate at **step 40** (old last-action order dropped 18.75 percentage points, exceeding the 15-point limit), but **passed at step 80**. In seed 2021, the reduced-rate arm passed at both 40 and 80 updates. This transient failure is preserved rather than hidden.

### Examples of old-skill regressions at step 80

- Seed 2020 original LR: previous first-actor order **−64.6 points**, grammar-action **−53.1 points**, first-action order **−50.0 points**; failed.
- Seed 2021 original LR: old QA action **−41.7 points**, first-action order **−40.6 points**, last-action order **−38.5 points**; failed.
- Seed 2020 reduced LR: worst previous role was first-action order, **−13.5 points** (allowed 15); passed all other old QA, grammar, order, copy and language checks.
- Seed 2021 reduced LR: worst previous role was first-action order, **−13.5 points**; passed the same checks.

The two seeds are not statistically independent models: both start from the same source checkpoint and share identical training words/structures. The paired optimizer randomization is useful for testing sensitivity, **not** establishing general performance confidence intervals.

## Interpretation and limits

**Observed:** Under the same 80 updates and same examples, lowering the AdamW learning rate from 0.00035 to 0.00010 greatly improved *in-sample* four-question accuracy **and** prevented disqualifying regressions in historical old skills, in both tested seeds.

**Hypothesis (not proven):** The previous step size may have moved the pretrained model too aggressively, destabilizing old role representations. We did not measure internal representations and cannot establish this mechanism from these outcomes alone. AdamW step magnitude also depends on adaptive optimizer state; the numerical learning rate is not the entire update geometry.

**Not established:** Reliability across new words, unseen actor/action combinations, untrained punctuation/syntax, or natural English; sustainable continual learning; a performance advantage on independent final tests; superiority across starting checkpoints. Old retention gates allow finite regressions and are limited synthetic validation sets. Training on 16 fixed synthetic sentences can be memorization.

The wall-clock run took **23.908 seconds** including setup and repeated model evaluations. Models were held in memory only. No weights were saved and the unchanged official V0.3 model remains the release.

## Decision

1. **Accept learning rate `0.00010` only as a promising training-policy candidate**, not as an official model update. Don't tune further on this disclosed 16-sentence training set.
2. Next **pre-register a fresh independent structural-transfer comparison** using this one fixed reduced rate against a matched alternative, while enforcing every old-role retention check. Split selection validation from one-time final examples; do not use the previously exposed V0.18 and V0.19 validation samples for selection.
3. Do not spend on GPU, increase model size, or archive new checkpoints until an independently validated, retention-safe improvement is replicated.

## Reproduction

Restore the existing full V0.10 research checkpoint archive described in `ARTIFACT_HANDOFF.md`. From the repository root:

```bash
python -m pytest -q tests/test_learning_rate_v020.py
python -m mentra.learning_rate_v020 --protocol BENCHMARK_V0.20_PROTOCOL.json --output benchmarks/v0.20_local_reproduction.json
```

The run will refuse to overwrite an existing report, checks both protocol and checkpoint digests, and **never scores an independent final test or writes model weights**. Detailed role-by-role and step-by-step scores are recorded in `benchmarks/v0.20_matched_learning_rate.json`.
