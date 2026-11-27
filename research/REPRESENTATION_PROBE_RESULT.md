# Representation probe — instrument invalid (2026-11-28)

Preregistration: [`REPRESENTATION_PROBE_PLAN.md`](REPRESENTATION_PROBE_PLAN.md).
Raw output: [`REPRESENTATION_PROBE_EVAL_RESULTS.json`](REPRESENTATION_PROBE_EVAL_RESULTS.json).
Frozen accepted `c91a3c2d…`; no training, promotion, architecture or threshold change.

## Measured result

2038 receipt-verified category rows; 24 train subjects / 6 held-out subjects (1590 / 448 rows).
Three superfamily classes with held-out majority baseline `0.5536`.

| Layer | Relation (held-out subjects) | Shuffle | Identity (same-subject row split) |
|---|---:|---:|---:|
| L0 | 0.5536 | 0.5536 | 0.8793 |
| L1 | 0.5536 | 0.5536 | 0.8695 |
| L2 | 0.5536 | 0.5536 | 0.8538 |
| L3 | 0.5536 | 0.5536 | 0.8548 |

Per-class relation recall at every layer: `[0.5536, 0.0, 0.0]` — the probe predicted only the
majority class.

## Verdict

`INSTRUMENT_INVALID`: the preregistered positive control requires identity ≥0.90 at some layer;
the observed maximum was 0.8793. By the preregistered rule, **no representation conclusion is drawn**
from this run and no capability is claimed. The run is preserved as evidence of an invalid instrument.

Descriptive observation only (not a verdict): relation accuracy exactly equalled the majority-class
baseline and the shuffled-label control at every layer, with zero recall for two of three classes.
That is what a majority-class predictor produces; it is not evidence either for or against an
internal relation code because the instrument did not validate.

## Integrity

- Checkpoint file SHA and accepted weights `c91a3c2d…` verified; frozen throughout.
- Full suite 387 passed; focused probe tests 5 passed.
- All prompts, subject lists, label permutation and per-class recall are in the raw artifact.
- No training, promotion, checkpoint or threshold change.
