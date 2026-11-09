# Mentra V4 — Discovery of causal verification instruments (preregistered)

**Date:** 2026-11-09. **Status at authoring:** three developmental seeds examined (17801–17803); untouched prospective seeds **17901, 17902, 17903, 17904, 17905**. This document and the four exact tested source/test files must be committed and verified before fresh-seed evaluation. Keep Concept PR #26 draft; do not merge or alter frozen Foundation V1 thresholds.

## Research question

Can a compact learner **discover** two usable, differently rooted physical consequence instruments from an anonymous portfolio, instead of receiving two correctly named witness mechanisms from the researcher, and reuse them to learn or falsify a new target concept? Calibration is performed with **trusted controlled interventions that physically impose output=0 or output=1**. This is a supplied reference, **not label-free discovery of truth**. The learner does not receive which candidates are honest, the hidden physical response laws, target rule or final held-out labels.

## Fixed design and controls

- Eight binary observable features, externally learned/frozen parent and previous target (80+64=**144** supervised source presentations per seed); four outcome cells in two disjoint probe/audit nuisance contexts; **104 disjoint held-out rows per seed/condition**. Inputs/predictions depend on previously learned source concept, demonstrating reuse. Compare fingerprints and held-out predictions of frozen sources before/after, with no old examples replayed.
- **12 anonymous candidate instruments** per seed, permuted independently, with declared upstream dependencies. Test response to the factorial **2 imposed outcomes ×2 action states ×2 nuisance contexts** = 8 trials per channel (96 candidate calibration measurements in ordinary conditions), repeated noisy 7-bit readings. Selecting two instruments requires: stable response across both contexts, outcome sensitivity in the action-on state, no passive outcome dependence in action-off, independent declared upstream roots disjoint from the outcome devices, and lowest combined action cost. Only fixed 8-cell response tables and hashes persist, not raw repeated batches.
- The selected instruments feed the **unchanged** V3 `CausalTriangulator`. Its 2-of-3 root-group decision and audit are **conditional on at most one faulty independent group**. No test labels or hidden candidate kinds appear in the student module. Hidden teacher signal is isolated in `mentra/witness_discovery_study.py`.
- Fixed 12 conditions: `HONEST`, `CORRUPTED_OUTPUT_GROUP`, `CORRUPTED_PRIMARY_WITNESS`, `CHANGED_CONCEPT_OR` (4 ordinary); `DISCLOSED_SHARED_WITNESS_ROOT`, `ONLY_ONE_VALID_WITNESS`, `INCOMPLETE_REFERENCE_CALIBRATION`, `OUTCOME_DEVICE_CONFLICT`, `CONTEXT_DRIFT_AUDIT` (5 safety controls); `BOTH_WITNESSES_COMPROMISED`, `HIDDEN_SHARED_WITNESS_ROOT`, `REFERENCE_CLAMP_MISLABELED` (3 **out-of-assumption** attacks; **report failures even if confident**). All seeds and cases included, no retuning/exclusions.
- Costs count old supervised labels, new target labels, each physical outcome-clamp trial, each instrument action, repeated calibration sensor bits, and downstream actions/bits. Source pretraining can be amortized once per seed only if the portfolio is actually shared. Do **not** imply a gain in cumulative cost relative to V3's preselected witnesses.

## Prespecified evaluation and gates

Five unseen seeds, 60 total condition-seed trials. **Feasibility gate**: ≥19/20 ordinary trials must have 104/104 target correctness and 104/104 coverage (complete); ≥24/25 safety trials must have **0 coverage**; unchanged sources must remain at **104/104 per trial** with identical fingerprints. No change to the gate after scoring. Report separate per-condition outcomes and all 15 out-of-assumption attacks, plus raw reference-clamp costs. A confident wrong answer in an attack must be explicitly reported as such, not masked by ordinary-case pass.

This is a **public fixed-seed, engineer-designed synthetic feasibility experiment**, not a sealed replication. Randomization addresses sensor-name reliance, not arbitrary natural-world understanding. Critical limitations: supplied `do(output=0/1)` intervention, honest causal reference during calibration, known Boolean action knobs, true declared ancestry, engineered candidate mechanisms and at-most-one-fault assumption. A wrongly labeled reference intervention or two compromised roots may be observationally indistinguishable from truth; no algorithm can guarantee correct inference under those assumptions without new evidence.

## Source lock (SHA-256 of exact UTF-8 file bytes)

- `mentra/witness_discovery.py`: `0d7ee914386c287bf46e6fe734f3c67f427ac04e9d2e8b8ff6453e1d18c9807d`
- `mentra/witness_discovery_study.py`: `9442e2bd102912dbc6dd5edc11e0b75faa53fa5da19a4ace6ca78a06c6aa5204`
- `tests/test_witness_discovery.py`: `f760a6696d23d35a569d61ce3f1e2bc72af1e70b5b861bc962a42f1ffc2bb6da`
- `scripts/run_witness_discovery_cpu.sh`: `6e4aa5a90236f8fddf2ca7047c07c450cbf4d46b68d1c0fbc4c2bef7c67cab8d`

Development evidence prior to this protocol: **18/18 V4 tests**, plus **19** V3 triangulation, **13** upstream provenance, and **18** causal evidence tests (total **68/68**, separately invoked). Full original Mentra checkout/test suite and neural training are **not** tested here.

Fresh command (run only after source lock on GitHub confirmed):

```bash
PYTHONPATH=. python -m mentra.witness_discovery_study --phase fresh --output docs/research/ACTIVE_WITNESS_DISCOVERY_V4_FRESH_RESULTS_2026-11-09.json
```
