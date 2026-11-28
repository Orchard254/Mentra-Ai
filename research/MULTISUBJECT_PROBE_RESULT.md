# Multi-subject binding probe — instrument invalid (2026-11-28)

Preregistration: [`MULTISUBJECT_PROBE_PLAN.md`](MULTISUBJECT_PROBE_PLAN.md).
Raw output: [`MULTISUBJECT_PROBE_EVAL_RESULTS.json`](MULTISUBJECT_PROBE_EVAL_RESULTS.json).
Frozen accepted `c91a3c2d…`; no training, promotion, gate or architecture change.

## Measured result

126 balanced cases from receipt-verified category facts (105 train / 21 held-out, two facts per
passage, queried superfamily never stated in the passage). Held-out chance baseline `0.3333`.

| Layer | Queried | Competing | Shuffle | Identity | Queried recall |
|---|---:|---:|---:|---:|---|
| L0 | 0.3810 | 0.3333 | **0.4762** | 0.8933 | 0.429 / 0.143 / 0.571 |
| L1 | 0.4762 | 0.1429 | **0.4286** | 0.9333 | 0.143 / 0.286 / 1.000 |
| L2 | 0.4286 | 0.1905 | 0.2857 | 0.8933 | 0.286 / 0.286 / 0.714 |
| L3 | 0.4762 | 0.1429 | 0.2857 | 0.8733 | 0.286 / 0.429 / 0.714 |

**Verdict: `INSTRUMENT_INVALID`.** The preregistered shuffle control requires ≤baseline+0.05
(≤0.3833); it was 0.4762 at L0 and 0.4286 at L1. The identity positive control passed only at L1
(0.9333 ≥0.90). By the declared rule, no binding conclusion is drawn from this run.

## Interpretation

The shuffled-label control exceeding chance at two layers means the probe pipeline did not provide a
valid chance calibration on this small held-out set, and the identity control was not consistently
above its gate. Queried-label accuracy was modest (0.38–0.48) and competing-label accuracy low at
L1/L3, but those patterns are **not interpreted** because the controls failed. This is an instrument
failure, not evidence that Mentra lacks subject-indexed binding.

The earlier positive single-subject result (`REPRESENTATION_PROBE_RESULT_V2.md`) stands unchanged:
category-context information is linearly decodable at the query-side subject position for unseen
nonce subjects. The multi-subject question remains open.

## Integrity

- Checkpoint file SHA `9595fb7f…` and probe source SHA `bde91069…` recorded; `c91a3c2d…` frozen.
- Full suite 397 passed; focused tests 6 passed at the last code commit.
- No training, promotion, architecture or threshold change.
