# Amended activation-interchange probe — no transfer detected at the tested position (2026-11-27)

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
Evaluator verdict: **`NO_USABLE_RELATION_IN_TESTED_PATHWAY`**, reason `negative`.

## Interpretation — deliberately narrow

The validated positive control is a **final prompt-position** intervention: at L2/L3 an answer-carrying
donor activation transfers on 80/80 pairs, with sham and opposite-answer unrelated donors at 0.000.
This establishes that the hooks can change behaviour and that the final-position intervention is
source-specific. It does **not** validate the primary intervention's target — the queried-subject
position is a different location, and its own positive-control attempts produced zero transfers.

Accordingly the defensible conclusion is:

> **No transferable subject-specific relation was detected through the tested queried-subject
> activation patch at blocks L0–L3.** The final-position control validates a different intervention
> location, not the queried-subject patch itself.

The result is informative but does not close the research question. It does not establish whether
subject-to-chain information is absent, distributed across other positions, or inaccessible through
this particular intervention. Untested alternatives include other token positions, attention paths,
the final head, and nonlinear/distributed codes. The earlier instrument-invalid run is not
retroactively validated by this one.

### Evidence limits to keep with the result

- The four negative controls all show 0 flips, but their valid denominators are small: sham and
  passage-subject and unrelated-position have `N_valid = 8` per layer, and shuffle has `N_valid = 3`.
  Zero rates there are encouraging but weak statistical assurance.
- Primary baseline accuracy is 0.1483: 89 of 600 cases were baseline-correct and entered `N_valid`.
  That meets the preregistered minimum of 60, but most primary questions were already answered
  incorrectly before patching, which limits what a zero flip rate can show.
- The evaluator's `NO_USABLE_RELATION_IN_TESTED_PATHWAY` label should be read together with these
  limits and the target-position caveat above; it is not a claim that the student lacks internal
  subject-to-chain knowledge.

Combined with prior results (subject identity decodable on a failed research checkpoint; binding not
linearly decodable there; four failed learning interventions), a representation/coordination
bottleneck remains a **working hypothesis**, not an established diagnosis; this run does not close
the alternative that the relation exists but is inaccessible to the tested intervention. No new
learning capability has been demonstrated.

## Integrity

No weights, thresholds, gates, lessons or tokenizer changed; checkpoint SHA re-verified against the
ledger. Full suite 365 passed; focused 17 passed. No promotion. `c91a3c2d…` is frozen.
