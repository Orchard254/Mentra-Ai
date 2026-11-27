# Read-only activation-interchange probe — instrument invalid (2026-11-27)

Preregistration: [`BINDING_BOTTLENECK_DIAGNOSIS.md`](BINDING_BOTTLENECK_DIAGNOSIS.md).
Raw measurement: [`BINDING_ACTIVATION_PROBE_EVAL_RESULTS.json`](BINDING_ACTIVATION_PROBE_EVAL_RESULTS.json).
Accepted student `c91a3c2d…` loaded with verified SHA; no training, no promotion, no gate change.
This instrument-invalid run is preserved for provenance. The later amended run with a validated
source-specific control is recorded in `BINDING_ACTIVATION_PROBE_RESULT_V2.md`; read the two together.

## What was run

600 primary cases were built from 39 TRAIN-verified subjects and the closed superfamily vocabulary,
with all four subject×label pairings excluded from the 662-pair training-exposure map. Activation
interchange was performed on the complete residual-stream output after each block L0–L3, with
sham, passage-subject no-op, unrelated-filler, shuffled-donor and queried-entity controls.

## Measured result

| Layer | N_valid | Baseline correct / incorrect | Baseline acc | Patched acc | Paired change | Donor-following flips | M_neg |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | 89 | 89 / 511 | 0.1483 | 0.1483 | 0.0000 | 0 / 89 = 0.000 | 0.000 |
| L1 | 89 | 89 / 511 | 0.1483 | 0.1500 | +0.0017 | 0 / 89 = 0.000 | 0.000 |
| L2 | 89 | 89 / 511 | 0.1483 | 0.1483 | 0.0000 | 0 / 89 = 0.000 | 0.000 |
| L3 | 89 | 89 / 511 | 0.1483 | 0.1483 | 0.0000 | 0 / 89 = 0.000 | 0.000 |

All four negative controls produced 0.000 flip rate at every layer (sham, passage-subject no-op,
unrelated filler, shuffled donor). There were no malformed answers (0 / 600).

**Positive control failed:** the queried-entity role control produced **0 flips in 80 valid pairs**
at every layer; the preregistered gate is ≥0.90 at some layer with ≥20 pairs.

## Verdict

`INSTRUMENT_INVALID`, reason `entity_control_failed`, `controls_ok = False`, `M = 0.0000`,
`M_neg = 0.0000`.

The preregistered rule forbids interpreting the primary zero-flip result when the positive control
fails. Therefore **no conclusion about subject-specific binding, representation or coordination is
drawn from this run**. The fact that the baseline binding accuracy is only 0.1483 is a separate
observation about the closed-set prompt format, not a passing or failing learning gate.

What the failure establishes: patching a queried-entity activation at the residual stream of
blocks L0–L3 did not redirect the model's correct role answer in any of 80 matched pairs, while the
model answered all 80 baselines correctly. The queried-subject intervention was the unresolved
variable **at that time**; the later positive-control investigation showed that patching machinery
does work at a different location (final prompt position) and that the queried-subject position still
produces zero transfers. That is a location finding, not evidence that the student lacks a
subject→chain representation. See `BINDING_POSITIVE_CONTROL_RESULT.md` and the V2 probe result.

## Integrity

- No candidate weights changed; checkpoint SHA still matches the ledger and `c91a3c2d…` is frozen.
- No threshold, gate, lesson, tokenizer or architecture change was made.
- Earlier invalid attempts (6-hour O(n²) stall; 600/600 malformed prompts; zero-valid entity spans)
  were stopped or discarded and are documented in `AUXILIARY_VERIFICATION_OUTPUT.md`.
- Full local suite: 363 passed; focused probe tests: 15 passed.
