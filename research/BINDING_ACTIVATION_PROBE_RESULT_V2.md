# Amended activation-interchange probe — valid negative in the tested pathway (2026-11-27)

Preregistration and amendment: [`BINDING_BOTTLENECK_DIAGNOSIS.md`](BINDING_BOTTLENECK_DIAGNOSIS.md)
(Amendment 2). Raw measurement: [`BINDING_ACTIVATION_PROBE_EVAL_RESULTS_V2.json`](BINDING_ACTIVATION_PROBE_EVAL_RESULTS_V2.json).
Accepted `c91a3c2d…` loaded with verified SHA; read-only, no training, no promotion, no gate change.
The earlier instrument-invalid run stays recorded in `BINDING_ACTIVATION_PROBE_RESULT.md`.

## Result

600 primary cases from 39 TRAIN-verified subjects; 662 taught pairs excluded; 0 malformed answers;
N_valid = 89 per layer (≥60 preregistered minimum). The primary intervention patches the queried
subject's residual activation from the donor into the recipient at the output of each block.

| Layer | Baseline correct / incorrect | Baseline acc | Patched acc | Paired change | Primary flips | Validated source control | Sham / unrelated / shuffle / passage-subject |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | 89 / 511 | 0.1483 | 0.1483 | 0.0000 | 0 / 89 = 0.000 | 0 / 80 = 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| L1 | 89 / 511 | 0.1483 | 0.1500 | +0.0017 | 0 / 89 = 0.000 | 16 / 80 = 0.200 | 0.000 / 0.000 / 0.000 / 0.000 |
| L2 | 89 / 511 | 0.1483 | 0.1483 | 0.0000 | 0 / 89 = 0.000 | 80 / 80 = 1.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| L3 | 89 / 511 | 0.1483 | 0.1483 | 0.0000 | 0 / 89 = 0.000 | 80 / 80 = 1.000 | 0.000 / 0.000 / 0.000 / 0.000 |

`M = 0.0000`, `M_neg = 0.0000`, `controls_ok = True`.
Verdict: **`NO_USABLE_RELATION_IN_TESTED_PATHWAY`**, reason `negative`.

## Interpretation

The preregistered positive control now passes at L2/L3 (80/80 donor-answer transfers with sham and
opposite-answer unrelated controls at 0.000), so the hook, position mapping and intervention are
validated and source-specific. Under that validated intervention, transferring the queried subject's
activation at the output of any block L0–L3 never changes the recipient's yes/no answer (0/89 at
each layer), and all four negative controls stay at zero.

This is a **valid negative for the tested pathway**: the queried-subject token's residual stream at
blocks L0–L3 of the accepted student does not carry a relation that this causal intervention can
transfer to the answer. It is not a proof that the network contains no subject-specific relation —
other token positions, attention paths, the final head, and nonlinear/distributed codes were not
tested. It also does not retroactively validate the earlier failed control; that run remains invalid.

Combined with prior results (subject identity decodable on a failed research checkpoint; binding not
linearly decodable there; four failed learning interventions), the most supported working diagnosis
remains a representation/coordination bottleneck rather than a mere output-format problem. No new
learning capability has been demonstrated by this run.

## Integrity

No weights, thresholds, gates, lessons or tokenizer changed; checkpoint SHA re-verified against the
ledger. Full suite 365 passed; focused 17 passed. No promotion. `c91a3c2d…` is frozen.
