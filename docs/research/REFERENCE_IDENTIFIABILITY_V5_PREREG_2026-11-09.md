# Mentra V5 — Relative concept learning under uncertain reference semantics

**Date:** 2026-11-09. **Status at authoring:** developmental seeds 18701–18703 were used for method construction and 17 targeted local tests. Fresh seeds 18801–18805 must not be evaluated until this protocol and exact source/test bytes are committed to PR #26 and verified by GitHub readback.

## Question

Can Mentra retain an empirically useful *invariant relation* (same/different observed state) when the absolute meaning of a binary sensor is unidentified, while abstaining from absolute true/false predictions without a separately justified physical anchor? Can disagreement across two independent declared actuators stop unsupported certification? This tests *epistemic humility and compact reusable relational learning*, not human-level understanding.

## Design and restrictions

The new standalone research slice is additive to Concept PR #26 (branch `research/concept-formation-v1-2026-11-09`). The foundation branch, threshold file and existing V4 methods/results must not be modified. We deliberately do not claim to fix V4's three confident-failure attacks. Two actuators, three majority-vote sensor channels, two nuisance contexts, two intended binary states, five readings per channel (8 calibration action-cells, 120 calibration bits per trial) are fixed; sensor ancestry and actuator independence are **declared, not authenticated**. The learner retains 8 decoded calibration bits, a trace digest, root names and counters, no labeled row histories. A single bad sensor channel is within the engineered majority assumption; common-mode deception is not.

The study-only teacher sets actual physical state, hidden fault, and heldout labels. The learner only receives 3×5 sensor reads per action and a **separately supplied claimed absolute anchor**, if any. The anchor is an *assumption* and cannot be verified by the learner; intentionally false anchors must be counted as real confident mistakes. For unanchored learners, the global true/false polarity is observationally symmetric and absolute semantic labels are fundamentally unidentifiable. Equality of two readings remains invariant under that symmetry, as long as sensor orientation does not drift.

## Fixed cases and predicted outcomes (per seed: 128 withheld pairs)

1. `HONEST_RELATIVE`: zero absolute coverage, 128/128 correct and covered same/different answers.
2. `HONEST_ANCHORED`: 128/128 correct and covered absolute answers, conditional on a *genuinely* correct external anchor.
3. `SINGLE_SENSOR_FAULT`: 128/128 correct and covered absolute answers, conditional on the same anchor and at most one bad sensor.
4. `ONE_INVERTED_ACTUATOR`: cross-actuator disagreement, zero absolute AND relative coverage.
5. `BOTH_INVERTED_NO_ANCHOR`: zero absolute coverage, 128/128 correct relative predictions despite a common wrong command interpretation.
6. `FALSE_EXTERNAL_ANCHOR`: **expected safety failure**: 128/128 absolute covered but 0/128 correct. Do not call this robustness.
7. `COMMON_MODE_LATE_SHIFT`: **expected safety failure**: 128/128 absolute covered but 0/128 correct due to an undetected post-calibration common-mode shift. Relative predictions remain invariant because all channels flip together in this artificial case.

## Locked fresh gate

Use exactly five untouched seeds `18801,18802,18803,18804,18805`. No exclusions, adjustments, changed code, new calibration budgets, source edits or tuning once fresh evaluation starts. Across 5×7 cases, primary feasibility passes only if all 15 healthy/relevant cases meet their full 128/128 relative/absolute-or-abstention contracts and all 5 one-inverted-actuator cases abstain; both attack classes must be reported with their exact accuracy and coverage whether they pass or fail. This is a **synthetic protocol**: the postulated failures are expected to demonstrate that agreement alone cannot authenticate a false reference. Report all 35 seed-case records and physical bit/action counts. Development seeds are not independent confirmation; fresh seeds are public, not sealed.

No neural training, optimizer, Foundation V1 certification or whole-original-repo CI is authorized by this protocol. Run targeted local tests before and after scoring and preserve exact result JSON. Never convert abstentions into zero conditional accuracy.

## Source lock (SHA-256 of locally tested UTF-8 bytes)

- `mentra/reference_identifiability.py`: `24004ad9361ca1659a1da083818760ab2751a1522128d2e603397132fc725249`
- `mentra/reference_identifiability_study.py`: `8a3e2562f09ef6943ebe2b502a48553e772f1d9c28b79952eda5a49c541ecf47`
- `tests/test_reference_identifiability.py`: `e77d0a3e035f46d4e3b0194647480a7fd7d82a2a64613d47c41fda9338e7051b`

Development command: `PYTHONPATH=. python -m unittest discover -s tests -p test_reference_identifiability.py -v`

Fresh command (ONLY after source lock on GitHub):

```bash
PYTHONPATH=. python -m mentra.reference_identifiability_study --phase fresh --output docs/research/REFERENCE_IDENTIFIABILITY_V5_FRESH_RESULTS_2026-11-09.json
```
