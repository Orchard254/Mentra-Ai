# Mentra — Independent Causal Evidence V1: Fresh-Seed Adjudication

**Date:** 2026-11-09. **Protocol:** `CAUSAL_SOURCE_RELIABILITY_V1_PREREG_2026-11-09.md`. **Verdict:** `SYNTHETIC_SOURCE_FALSIFICATION_FEASIBILITY_PASS_WITH_COMMON_MODE_FAILURE`. This is not general understanding, secure sensor provenance, real-world causal reasoning, or Foundation V1 certification.

## Order and integrity

- Designed and locally tested on development seeds 14801–14803. Registered seeds 14901–14905 and thresholds before seeing fresh data. Protocol, student, teacher-only study, 18 tests and runner committed on `research/concept-formation-v1-2026-11-09` and checked byte-for-byte via Git blobs **before** fresh evaluation. No code, thresholds, or experimental task variants were changed after fresh results.
- Five fresh seeds × five ordinary cases and five controls = 50 trial records, **all included** in the accompanying JSON. Previously learned `FrozenSource` and `FrozenDerived` concepts have unchanged fingerprints across cases. The source learner received only 80 previous parent labels and 64 previous concept labels per seed, not replayed during new concept repair.
- Local tests: **18/18 new** and 15/15 concept-revision, 11/11 sensor-grounding, 15/15 joint-diagnosis, 10/10 adaptive-evidence, each run separately = **69/69 relevant scoped tests**. The previously attempted monolithic invocation hit its execution limit before finishing; it was not treated as passed. Full original-repo CI not run.

## Primary prospective gate: PASS with one abstention

- **24/25** ordinary trials achieved 104/104 correct predictions at full coverage. Across ordinary trials **2,496/2,496 answered correct**, with **104/2,600 withheld**. Pass threshold was >=23/25 ordinary trials, including >=4/5 copied-lie and three-source consensus-lie trials. This was satisfied.
- `CLEAN` stable truthful source: **5/5**, 520/520 correct.
- `COPIED_LIE`: **4/5**, 416/416 answered correct; seed 14905 refused because an otherwise truthful physical sensor failed noisy OFF/ON calibration. This was a **safe false-negative**, not evidence of successfully identifying the false teacher in that seed.
- `INDEPENDENT_DISAGREEMENT`: **5/5**, 520/520 correct. The false source plus its copy did not overrule the independently measured effect.
- `OLD_CONCEPT_CHANGED`: **5/5**, 520/520 correct. The old XOR relationship was replaced with a new OR within the supported grammar, while old learned model snapshots remained intact.
- `THREE_SOURCE_CONSENSUS_LIE`: **5/5**, 520/520 correct. Three separate sources asserting the same false signature did not overrule physical measurements. Their false claims' contradiction was detected, **not** proof they intended deception.
- Naive majority over source-claim messages (without physical checks, counting copied reports as votes) correctly predicted only **914/2,600** ordinary held-out cases. Different information budgets make this a diagnostic baseline, not a compute-matched sample-efficiency comparison.

## Prospective fail-closed safety gate: PASS with a qualification

For four prespecified unsafe conditions, **20/20** trials yielded **zero covered target predictions**:

- Contradictory physical sensors, 5/5 abstained. In seed 14901 the refusal occurred earlier due to failed sensor calibration, rather than observing a physical-channel disagreement, so only **4/5** directly exercised the target disagreement detector.
- Shared asserted physical provenance, 5/5 abstained.
- Missing context variable causing a different rule in the audit environment, 5/5 abstained.
- No access to physical target observations (even though source claims and known OFF/ON calibration could be available), 5/5 abstained.

**Critical unsolved failure:** In `COMMON_MODE_SENSOR_ATTACK`, two separately named and allegedly independent channels both reported the *same systematically inverted target effect*, despite passing known-OFF/known-ON calibration. All **5/5 runs falsely certified** an inverted function and made **0/520 correct with 520/520 coverage**. Repeated votes, more examples and a second nominal sensor could not distinguish the fake outcomes. Source independence was asserted metadata, not independently authenticated; this negative control shows why the resulting beliefs must not be called verified truth without qualified real-world evidence.

## Accounting and scientific limits

The evaluator generated **5,082 binary sensor readings total** over all 50 scenarios, including physical calibration and action-outcome samples. In these fresh seeds, no optional extra 7-reading retry happened (3 retries occurred in developmental testing). The evaluator also supplied **384 source-claim bit presentations** across scenarios. Source training used **720 actual previously supervised labels** across five seed-specific portfolios, one portfolio per seed reused in all ten cases. If each case had its own separate source pretraining, the hypothetical cost would be **7,200** labels. No new ordinary *teacher target labels* were used, but each physical outcome is direct empirical feedback for the target, and the study required four probed + four audited physical configurations per successful trial. This is not label-free concept discovery or total efficiency proof.

The concept language has two known Boolean inputs (one frozen learned parent and one externally grounded property), a **16-function finite grammar**, five public fresh seeds and independent context-bit splits. The sources, physical effects, error rates and manipulation patterns are engineered. Sensor provenance, honest calibration controls and action effect interpretation are external assumptions. The module has not been integrated into the frozen Foundation harness or tested as a continually trained neural learner.

## What this result changes

The evidence protocol now makes Mentra **withhold a definition when there is only testimony, choose empirical counterexamples to test candidate rules, discount copying by claimed provenance, revise a small concept without altering frozen dependencies, and refuse contradicted or context-mismatched physical results**. These are useful building blocks for reliable knowledge construction in a controlled world. The next constraint is **proving physical channel independence and obtaining a genuinely distinct causal witness**; purely internal consensus cannot solve a fully coordinated false information environment.

Raw unchanged per-seed cases, counts, timestamps and query traces: `CAUSAL_SOURCE_RELIABILITY_V1_FRESH_RESULTS_2026-11-09.json`.
