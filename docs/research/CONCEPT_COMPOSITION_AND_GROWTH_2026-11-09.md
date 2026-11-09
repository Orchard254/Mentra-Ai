# Mentra Concept Formation: evidence-driven relational composition and capacity growth

**Date:** 2026-11-09  
**Branch:** `research/concept-formation-v1-2026-11-09`  
**Status:** Exploratory CPU-only symbolic concept research; **not** validated semantic intelligence, neural learning or Foundation V1 certification.

## Objective

A concept learner should not merely save examples or rank a fixed list of candidate definitions. It should integrate evidence into reusable relations, construct new expressions when simpler ones fail, and abstain when its current representation cannot justify a claim.

This addition is deliberately small and auditable. The teacher supplies **grounded Boolean features and the correct binary outcome**. The learner receives only those observations. It has no direct access to the teacher's rule definitions or the evaluation code.

## What was implemented

`mentra/concept_composition.py` introduces:

- `StreamingConceptComposer`: streaming positive/negative marginal counts for every feature subset up to a declared interaction arity, not per-object example records. It synthesizes a minimal disjunctive-normal-form (DNF) expression from the aggregate counts *when each represented context is sufficiently supported and uncontradicted*. It does **not** prelist XOR, OR, or target-specific equations as hypotheses. A learned rule has explicit predicates and OR/AND structure and can evaluate unseen full feature vectors.
- `EvolvingConcept`: conservative wrapper over the prior `GuardedConceptBelief`. It keeps proven in-class conjunctions when appropriate, but adopts a newly synthesized expression when the old best conjunction conflicts with at least two observations and an alternative expression explains the aggregated evidence. It abstains on unsupported representations; does not override the original Foundation learning pipeline.
- `expand_capacity(4)`: when current interactions cannot explain observations, start **new, initially empty fourth-order marginal counters**. Earlier three-way evidence is retained as a compressed belief, but never replayed into these new counters. Fresh observations are necessary before the higher-order rule can be formed. Growth is capped at four features in this proof of concept, requiring an explicit, staged capacity change. This is not unrestricted neural architecture growth.
- `ask_next`: requests a candidate from a caller-supplied pool for an under-observed interaction context. The caller manages candidate IDs and prior visits; the learner does not store them.
- `minimum_counterfactual`: produces the smallest feature flip changing the current expression's prediction, **not** evidence of causality.
- `export_belief` / `from_belief`: compact-state persistence with strict length, count and arity-window checks. After a trusted correction, historical evidence-fit diagnostics are invalidated. After capacity expansion, correction of a historical event is **refused** without a separate external provenance source, since original rows were never stored.

**Memory bound:** for six Boolean features and interactions up to arity three, the composer allocates 466 count slots; for eight features the three-way state uses 1,154 slots, rising to 3,394 after fourth-order expansion. The base concept belief is separate (233 slots for six features, 577 for eight). These are bounded numbers of scalar *slots*, not fixed byte counts as Python integer magnitudes grow; complexity depends on the feature schema and maximum interaction order, **not the number of observations**. No complete feature-vector example history is stored in either learned state.

## Public developmental experiment

`mentra/concept_composition_study.py` is a standard-library, synthetic teacher/evaluator. The feature schemas and logical outcome functions are externally defined, and the test conditions were visible during development. No terminal set is secret or independently sealed; results are **developmental**, not confirmatory.

| Evaluation | Training observations | Held-out configurations | Covered | Correct |
| --- | ---: | ---: | ---: | ---: |
| Existing four conjunction concepts (pooled) | 40 per concept | 96 | 96 | 96 |
| New XOR relationship (two features) | 40 | 24 | 24 | 24 |
| New OR relationship (two features) | 40 | 24 | 24 | 24 |
| New `(a AND b) OR c` composition | 40 | 24 | 24 | 24 |
| Four-property parity, grown architecture (3 data orders) | 40 before growth + 130 new, each | 258 pooled | 258 | 258 |
| Four-property parity, original fixed-order-3 model (3 data orders) | 170 per seed | 258 pooled | **0** | 0 (abstained; not 0% conditional accuracy) |
| Five-property parity, capped at order 4 | 40 + 130 | 86 | **0** | 0 (abstained) |
| **Known false positive:** four-property AND/OR relation in small public split | 40 | 24 | 24 | **20** |

For the grown parity study, three deterministic data orders 6101–6103 used an 8-feature, 256-configuration universe. Each partition has **40 initial**, **130 new** and **86 distinct held-out** vectors. No input vector appears in more than one partition. After 40 observations, the learner had no supported expression; the fourth-order counters were initialized to *zero*. Only the 130 later observations filled them. Each grown model then inferred an eight-clause parity-of-four expression from the marginal evidence and predicted the 86 held-out configurations correctly. The fixed-order-three counterpart saw the same combined 170 observations but abstained, so coverage and conditional accuracy must be reported separately.

The four-feature AND/OR challenge demonstrates the key failure: a lower-arity expression can accidentally fit every observed case yet make incorrect predictions on unseen combinations. Here it produced an apparently acceptable definition with **20/24** held-out accuracy. We do not conceal this with the successful parity results. This guard is **not yet reliable model adequacy testing**.

## Why this is still not general understanding

- Feature meanings are named by the experimenter, represented as externally supplied True/False observations; Mentra cannot infer them from raw language, images or experience.
- The inference grammar—bounded Boolean AND/OR/NOT over 2–4 features—is programmed, even though particular definitions are synthesized from data. This is structured rule induction, not unconstrained discovery of any meaning.
- The teacher's labels remain required and noise or distribution shift can break exact-consistency rule synthesis.
- There is no shared cross-concept representation learning, no neural parameter update, and no demonstrated causal inference, zero-rehearsal multi-skill retention, or reduced incremental training cost.
- Schema/arity growth increases internal capacity, and the higher-order counters need new observations; **no claim of zero-cost adaptation**.
- The public challenges and heuristic guards are development sets; never call these sealed or independent confirmations.

## Validation and repository integrity

Local workspace used Python 3.13.5, standard library only: `bash scripts/run_concept_composition_cpu.sh` runs the **45/45 Concept Formation targeted tests** and public development study, without network, Actions, GPU, optimizer or model checkpoint. It is a subset workspace with a lightweight `mentra/__init__.py`; original repository package imports and the full Foundation test suite have **not** run in a true Git checkout. The new files were committed to the **draft** Concept Formation PR #26, based on `research/foundation-v1-2026-11-06`.

**Unchanged:** frozen threshold blob SHA-1 `9e29c876ec584a629da3aa2fc056b532be0d47bf`, Foundation owner approval gate, old experimental adjudications. The older arithmetic PR #25 remains **closed without merge**. GitHub Actions remains unused because account credits are unavailable.

## Next research gate

Before claiming concept understanding, build a distinct independently held task distribution that includes unseen combinations of already learned concepts, noisy/corrected evidence, and extra features invented from **raw observations**, with a strong prior/example-memory and grammar-search baseline. Measure selective accuracy *and coverage*, cost per acquired concept, cross-concept reuse, and retention under sequential new concepts. A simple public 100% arithmetic or Boolean evaluation is insufficient.
