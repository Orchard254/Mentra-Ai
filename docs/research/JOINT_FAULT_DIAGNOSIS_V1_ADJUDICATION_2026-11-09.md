# Mentra Joint Fault Diagnosis V1 — nonselective post-run adjudication

Date: 2026-11-09. **Registered full-coverage feasibility gate: NOT PASSED.** The previously committed preregistration and exact learner/source/test files were byte-verified on GitHub **before** fresh seeds 13601–13605. The scripts were not modified during evaluation; development seeds 13501–13503 informed the design and are not included as prospective evidence.

## Fresh ordinary trials: 25/25 completed, 24/25 mastered

| Condition | Mastered seeds | Correct / covered / possible held-out predictions | Diagnosis |
|---|---:|---:|---|
| Sensor rewiring only | 5/5 | 270 /270 /270 | `SENSORS_UPDATED_AND_NOISY_FEEDBACK` |
| Actual rule change only | 5/5 | 270 /270 /270 | `CONCEPT_UPDATED` |
| Sensor and rule change combined | 5/5 | 270 /270 /270 | `SENSORS_AND_CONCEPT_UPDATED` |
| Erroneous teacher feedback, no genuine rule change | **4/5** | **216 /216 /270** | Four revalidated old rule; seed **13602** abstained with `TEACHER_EVIDENCE_AMBIGUOUS` |
| No changes or feedback errors | 5/5 | 270 /270 /270 | `CONCEPT_RETAINED` |
| **TOTAL** | **24/25** | **1,296 /1,296 /1,350** | **54 withheld, 0 observed incorrect** |

The predeclared strict criterion required **all 25 trials with full coverage**. It therefore **FAILS**. The failure is safe abstention at a 5:4/4:5 teacher vote, not a false concept update. There were no failed code executions or omitted seeds. Parent and unaffected sibling scored 1,296/1,296 each under accepted sensor decoding; no stale dependent predictions were exposed (0/1,350), and all saved prior concept fingerprints remained unchanged.

### Four independent five-seed adversarial controls

| Negative control | Observed result | Interpretation |
|---|---|---|
| Wrong action IDs while calibrating | 5/5 blocked, **0/270 coverage** | Refused to reinterpret sensor error as a new concept |
| Only eight calibration pairs per action | 5/5 blocked, **0/270 coverage** | Refused unsupported sensor alignment before receiving concept answers |
| Target-learning teacher lies coherently, **independent true audit** | 5/5 refused, **0/270 coverage** | Audit detected wrong candidate and prevented promotion |
| Target-learning teacher lies coherently, **same lying audit** | **0/270 correct, 270/270 covered**, falsely certified all five | **Fundamental unresolved weakness: correlated false evidence can make a false concept appear certain** |

The last result is deliberately preserved as an **unsafe false-certification negative control**. Repeating the same false story cannot establish independent truth. A separate auditable evidence source helps but is an assumption, not a capability the system can guarantee without an external trust mechanism.

## Actual resource accounting

- **Previously learned portfolio:** 272 labeled presentations **per independent condition per seed**, conservatively 6,800 earlier supervised presentations across the 25 separate executions. Prior knowledge is used as immutable model state; old examples are **not replayed** into the new-world repairer.
- **New-room teacher:** 619 distinct concept questions × 9 responses each = **5,571 supervised binary responses** across the 25 trials, including source anchors, adaptive target questions and independent audits. Of these: SENSOR_ONLY 1,134; RULE_ONLY 1,152; BOTH 1,152; NOISE_ONLY 999; CLEAN 1,134. The NOISE_ONLY count is lower because the ambiguous seed aborted instead of demanding further answers.
- **Unlabelled physical calibration:** each ordinary trial used 256 before/after transition pairs for an immutable reference and 256 for the destination, **12,800 total paired transitions** across 25 trials. Sensor-decoding cost is also recorded as 5 frames per physical state read; 1,350 held-out evaluations ×5 = 6,750 additional frames.
- **Actual requested action activations during anchor / query / audit probing:** 967 across ordinary trials (SENSOR_ONLY 198, RULE_ONLY 203, BOTH 203, NOISE_ONLY 165, CLEAN 198), excluding calibration interventions and held-out readout events.
- **No old or new raw label-feature training rows stored** by the learner. It retains bounded calibration counters, version-space hypotheses, query IDs, transcript digests and immutable prior concept fingerprints. The hypothesis catalog grows with the predefined grammar, not with example count.
- All 45 control trial outcomes were evaluated separately (25 ordinary + 20 negative), and control costs appear separately in raw JSON; they are not hidden in the ordinary cost total.

## Provenance, code, and independent limitations

The initial batch command was interrupted by the execution time limit **after saving 16 complete trials** (through 13604 SENSOR_ONLY). Administrative continuation ran **only the remaining nine, in the preregistered order**, and appended to the original JSON without re-evaluating or deleting any completed cell. Separate controls were similarly appended in fixed preregistered order. There were no post-results model, voting-rule or seed changes. The individual experiment log and final raw JSON are provided with the reproducible package.

Post-run targeted local tests: **15/15 PASS**, Python 3.13.5. This is not an original full-repository CI pass. The original Foundation V1 threshold Git blob `9e29c876ec584a629da3aa2fc056b532be0d47bf` is unchanged; no neural learning, Foundation training, GitHub Actions, or merging was performed.

The correct interpretation is **a bounded fault-isolation mechanism with demonstrated safe abstention and an important negative safety result**, not a general self-correcting semantic learner. The old parent concepts were learned from already named synthetic Boolean properties; action IDs remain stable; noisy supervision is simulated and independently sampled; the target repair grammar is engineered; tests use public seed splits, not an external sealed benchmark. No independent real-world concept meaning or physical cause inference has been established.

## Next research decision (separate experiment)

An ambiguous 9-response vote is a **request for more evidence**, not an unrepairable world state. A promising next amendment is to request an extra block of independent responses only on that uncertainty, refuse if the aggregate still fails a locked quorum, and report the additional supervision cost. Because this idea comes from inspecting fresh seed 13602, it must be treated as **post-hoc exploratory** and only evaluated prospectively on **different untouched seeds**. Do not backdate this amendment or revise the V1 fail verdict.
