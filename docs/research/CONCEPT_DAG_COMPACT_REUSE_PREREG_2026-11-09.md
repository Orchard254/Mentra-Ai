# Mentra concept DAG: no-duplicate-ancestry and multi-step reuse pre-registration

**2026-11-09 · Protocol and exact source committed BEFORE fresh replication**

## Research question

Can the Concept Formation learner preserve successful three-hop knowledge reuse while replacing recursively copied prior-concept snapshots with a **single shared, content-addressed concept graph**? Can the saved knowledge be restored without raw observation rows or a precomputed full input/output table, and will tampering with an operator, state hash, or dependency be rejected? This is a memory/representational reuse mechanism in an 8-feature Boolean research world, not an independent claim of natural-language understanding or general semantic intelligence.

## Data, arms, and fixed seeds

- Development seeds inspected: **8051, 8052**. Untouched, fixed *public* replication seeds: **8141,8142,8143,8144,8145**, all scored once regardless of outcome. Not cryptographically hidden.
- Teacher-generated 8-bit Boolean inputs, permuted feature roles per seed; 256 possible configurations each. Disjoint sets: **80 source, 40 target1, 40 target2, 40 target3, 56 heldout**. Full heldout accuracy AND coverage required. Source learning receives externally supplied binary teacher feedback.
- Three learned and frozen source concepts each cost 80 labels. Target1 combines two frozen learned concepts; Target2 combines learned Target1 and a property; Target3 combines Target2 and a different source concept. All prior source concepts and targets remain unchanged.
- Compact registry arm: store each source's learned belief once, and each derived target's own streamed evidence counts and short two-node Boolean operator; reference existing nodes by name and a SHA-256 content fingerprint. A restored graph must exactly reproduce predictions. **No raw observed example rows** and no 256-case truth table persisted.
- Legacy comparison arm: the earlier unmodified nested `ConceptGraph` implementation receives identical source models and the same 40 examples per target; measure **sum of the three recursively serialized target JSON snapshots**. This is a *storage* benchmark, not an equal-capacity neural or total-compute comparison.
- Negative controls: (a) omitted required source or immediately necessary derived target, (b) raw-feature only scratch composer max_arity=4, each receiving the same 40 target labels. Controls are not equally expressive; their acquisition beyond the 40-label cap is right-censored.

## Predeclared decision gate

A **compact DAG feasibility pass** requires at least **4/5 fresh seeds** satisfying all: three target concepts each achieve exactly 56/56 heldout prediction coverage and correctness by 40 observations; earlier source and derived hashes remain identical; restored graph predictions match exactly; no recorded raw-example rows; full concept identities and dependency hashes validated; compact-registry serialized bytes less than **35%** of the sum of three recursive legacy target snapshots for that seed. At least 4/5 must also show no full mastery from missing-prior and raw scratch controls. Report all seeds even if negative. A 5/5 pass is encouraging but remains research-only.

## Computational and epistemic limits

- **360 actual supervised label presentations per main pipeline per seed**: 3×80 for source portfolio +3×40 for new targets. Other comparison arms consume additional training presentations, reported separately. The compact registry itself uses no neural training or optimizer.
- New source concept node count grows with the number of concepts; per-new-target marginal candidate count grows approximately as the square of available primitive nodes. This is NOT fixed memory across number of concepts. It is merely independent of the number of *observations* for a fixed graph.
- Content hashes are integrity checks of state, not authenticated signatures against a malicious author who can replace every hash. The evidence-derived 2-input operator is separately validated on restoration. This is NOT a verified knowledge proof or robust adversarial ML system.
- Open-world or natural-language understanding, causal semantics, ability to discover entirely new raw features, genuinely private terminal confirmation, noise calibration, and fair total-cost advantage remain untested.
- Frozen Foundation V1 thresholds/checkpoints, owner gates and earlier experimental adjudications must remain unchanged. Do not use GitHub Actions because account credits were reported unavailable. Keep Concept Formation PR #26 draft until broader validation.

## Exact source SHA-256 (locked)

- `mentra/concept_dag.py`: `78769fc6ff1d28de891bd48e22e806327dbf735fc0fe2870de2edb7ebbc0cdbb`
- `mentra/concept_dag_study.py`: `e03a43fa460710b52a2203e5596b8a417ae7f895fdf29f3d678423a99a42bde1`
- `tests/test_concept_dag.py`: `0f9560a33b685897e7362349f445cd15a9630911461e70ca2d85db5654606166`
- `scripts/run_concept_dag_cpu.sh`: `0cde0977861b76a4cba8c1028e8c7650126315cb11fbefabe4ea7165037adb33`

Local development results on 8051 and 8052: 3/3 target stages mastered on each seed (56/56 each); compact registry about 24.5% of recursive legacy bytes in both. The **8 new scoped tests passed** on development source; full-repository CI and original Mentra checkout were not used. The fresh seeds MUST NOT run until code and this prereg are committed and verified.
