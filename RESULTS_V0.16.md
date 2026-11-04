# Mentra V0.16 — Matched-minibatch scheduling and gradient clipping calibration

**Status: DIAGNOSTIC ONLY. No trained checkpoint promoted or saved.** Official stable model remains V0.3.

## Why run this

V0.13 and V0.14 revealed per-skill forgetting even with balanced rehearsal; V0.15 measured variable gradient conflict but did not establish a causal mechanism. Instead of adding gradient projection or training longer, V0.16 isolates two inexpensive interventions: distributing old-skill rehearsal steps through training, and reducing the global gradient norm cap.

## Protocol and leakage boundaries

- Precommitted **frozen specification**: `BENCHMARK_V0.16_DIAGNOSTIC_PROTOCOL.json`, GitHub commit `f018f466ab4a4b48dd72e5010add8fa74b97ab14`, before any model training/evaluation for this milestone. Protocol digest: `5b5cb0d1f99cda136b1d338ed8c45f1943de0dec69e8ef309763b7da333a28c7`.
- One unchanged V0.10 source checkpoint: `checkpoints/seed1012/mentra-v0.10-contrastive.pt` SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`; verified again after the pilot.
- **Calibration data only**: V0.14 pilot seed 1410 *training* examples and its already exposed *validation* families. V0.14 final-test data and all other independent final-test data remain unevaluated; this milestone cannot establish generalization or justify promotion.
- Precompute exactly **40 minibatches** (batch size 16) once, with input/target SHA-256 fingerprints. Every arm processes those same 40 batches exactly once; the total exposure by category and by old role is identical, although order differs. 24 new-task updates, 4 prior-order, 4 grammar, 4 old QA, 2 copying and 2 language replay.
- All arms use the same original weights, 40 AdamW updates and learning rate 0.00012; no new data, parameter-count changes or checkpoint selection.
- Three fixed arms:
  - `blocked_clip1`: 12 new-task updates followed by grouped old-role rehearsal (repeating twice), gradient norm cap 1.0.
  - `spaced_clip1`: distribute exactly the same old-role batches across the 20-update cycle, cap 1.0. This isolates **batch ordering**.
  - `spaced_clip025`: same batch order as `spaced_clip1`, cap 0.25. This isolates **gradient clipping threshold**.
- Gate: protect every old QA, grammar and order role separately (0.10, 0.20 and 0.15 absolute accuracy drop limits respectively), plus previous copying and language-loss criteria. To continue a new trial, a candidate must both pass all gates and increase complete four-question validation sentences.

## Observed results

| Arm | Complete sentences, exposed validation | All retention gates | Clipped updates | Mean raw gradient norm |
|---|---:|---|---:|---:|
| Blocked, clip 1.0 | **0/72** | Passed | 38/40 | 26.31 |
| Spaced, clip 1.0 | **0/72** | Passed | 36/40 | 18.98 |
| Spaced, clip 0.25 | **0/72** | Passed | 38/40 | 19.51 |

Per-role changes versus the unchanged starting checkpoint:

| Previous skill | Starting | Blocked, clip 1 | Spaced, clip 1 | Spaced, clip 0.25 |
|---|---:|---:|---:|---:|
| Grammar Action? | 93.8% | 81.2% | **100.0%** | **100.0%** |
| Prior first actor | 83.3% | 69.8% | 72.9% | **75.0%** |
| Prior first action | 61.5% | 63.5% | 46.9% | 46.9% |
| Prior last actor | 1.0% | 14.6% | 12.5% | 10.4% |

Old copying stayed at 100% on the sampled validation; language loss improved in all arms. **These values are correlated, small-set diagnostic numbers, not confidence intervals.** The first-action retention decline of 14.6 points in the spaced arms barely clears the 15-point gate; the zero complete-sentence result makes all arms ineligible for further development regardless.

The mean pre-clip norms are measured *before* clipping and differ because optimizer state evolves under each arm. Clipping was already active for nearly every update with cap 1.0, so tightening it further was not a new mechanism. With AdamW, scaling a gradient does not necessarily scale the parameter update proportionally because of moment normalization; raw norm caps alone should not be interpreted as a proportional step-size reduction.

The pilot used about **21.5 s** including shared data preparation, model evaluations and training; training iterations took roughly 2.7–2.9 s per arm (excluding setup and initial evaluations).

## Interpretation

**VERIFIED:** The three schedules were matched on the exact precomputed batch multiset. All three kept old skills within the specified gates, but **none learned the new all-four capability at 40 updates**. Spacing helped the grammar-action score in this one diagnostic but worsened first-action retention. A lower clip bound was not a robust solution in this pilot.

**NOT VERIFIED:** That the scheduling/clipping methods would fail after longer training, that the change would or would not generalize to independent structures, or that gradient conflict is the only cause of forgetting. This one-source, short-run, exposed-validation diagnostic is not an effectiveness trial.

**DECISION:** Do not extend to a full V0.16 experiment, save weights, promote an official model, or spend GPU resources. Keep original V0.3 stable; preserve the V0.10 cold archive and V0.12 incremental archive in ChatGPT Library. GitHub stores the frozen protocol, exact code, tests and machine-readable diagnostic; there is **no new binary archive**.

## Next recommended gate

Before V0.17 optimization, establish a **minimal learnability sanity test**: can the existing byte-level 254,592-parameter student overfit a tiny set of two-event examples with all four question labels, retaining exact question discrimination? If it cannot, inspect answer masking, conditioning, context and optimization before introducing more training strategies. If it can, compare how quickly it learns a slightly larger set, then freeze new structural splits for an independent generalization study. No bigger model or GPU until this foundation is measured.

## Reproduce

After restoring the known source checkpoints (see `ARTIFACT_HANDOFF.md`):

```bash
python -m pytest -q tests/test_optimization_pilot_v016.py
python -m mentra.optimization_pilot_v016 \
  --protocol BENCHMARK_V0.16_DIAGNOSTIC_PROTOCOL.json \
  --report benchmarks/v0.16_optimizer_pilot.json
```

The script refuses to overwrite an existing report. The raw JSON includes every minibatch fingerprint, per-role retention result, gradient norm measurements, and wall-clock timing. No checkpoint is ever saved.
