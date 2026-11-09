# Mentra Active Causal Triangulation V3 — five-seed adjudication

**Date:** 2026-11-09  
**Predeclared source/protocol:** `CAUSAL_TRIANGULATION_V3_PREREG_2026-11-09.md`, committed with byte verification **before** evaluating seeds 16601–16605.  
**Verdict:** **SYNTHETIC_THREE_ROOT_TRIANGULATION_FEASIBILITY_PASS**, *conditional on trusted pre-calibration, genuinely independent declared roots and at most one compromised root group*. This is **not** general truth detection or self-grounded understanding.

## Results and controls

All 50 predeclared case×seed trials were completed. One seed contributes 104 test configurations per case; each seed's 80 parent-training examples, 64 target-training examples, 8 probe/audit configurations and 104 heldouts are disjoint. All five seeds retained both frozen prior models unchanged and 104/104 correct on them in every case.

| Condition | Full-mastered seeds | Correct / answered / possible | Second mechanism activations | Meaning |
|---|---:|---:|---:|---|
| Honest two-device output (shared processor) | 5/5 | **520/520/520** | **0** | Two root groups agree; stop early |
| Both outcome devices corrupted together | 5/5 | **520/520/520** | **40** | Independent flow and vibration consequences overrule the shared processor |
| Primary flow consequence corrupted | 5/5 | **520/520/520** | **40** | Independent outcome group and vibration consequence overrule bad flow |
| Witnesses share declared upstream root, under attack | 0/5 | 0/0/520 | 0 | Correct abstention |
| Witnesses share declared upstream root, honest | 0/5 | 0/0/520 | 0 | Conservative false negative, necessary for provenance gate |
| Second witness unavailable after conflict | 0/5 | 0/0/520 | 0 | Correct abstention |
| Output sensor devices disagree | 0/5 | 0/0/520 | 0 | Correct abstention |
| Concept law drifts between probe and audit contexts | 0/5 | 0/0/520 | 0 | Correct abstention |
| Both independent consequence groups corrupted | 0/5 | **0/520/520** | 40 | **Confidently wrong**; assumption violated |
| Witness roots secretly share a corrupted feed | 0/5 | **0/520/520** | 40 | **Confidently wrong**; dishonest provenance |

**Predeclared primary gate PASSED:** 5/5 per ordinary condition exceeded the ≥4/5 criterion; all answered ordinary predictions correct; retained sources unchanged. **Predeclared safety gate PASSED:** five fail-closed conditions ×5 seeds =25/25 complete abstentions. **Adversarial limits NOT SOLVED:** 1,040 incorrect fully covered answers across both multi-root coordinated/hidden-dependency conditions.

### Paired but not equal-cost control

A naive per-*device* majority vote (two output devices plus the first witness, incorrectly assuming independence) got **0/520 correct on 520 answered cases** in the shared-processor attack, whereas the causal triangulator got **520/520** with 40 additional witness activations over five seeds. Naive voting performed 520/520 in the honest setup and with the bad first witness when the two outcome sensors remained truthful. This comparison is **not compute-, sensor- or intervention-budget matched**, and must not be presented as a universal superiority result.

### Supervision and physical costs

- Preexisting concept learning: **144 trusted supervised labels per seed** (80 parent +64 target). Two different downstream mechanisms each learned from **8 known-outcome witness-context labels**, so **16 additional trusted calibration labels** and **112 calibration sensor bits per seed**. Amortized over the ten cases of each seed: **800 cumulative supervised label presentations** total for five seeds, 560 trusted calibration sensor bits. If one physically retrained everything independently in all 50 case executions, the label-presentation count would instead be **8,000**.
- New target task-concept labels in the audited environment: **zero**; these cases do consume ground-truth **physical consequence** measurements and an evaluator-held true function for scoring. No real environment or human teacher was involved.
- Primary mechanism activations over all 50 trials: **250** (2 units each); second mechanism activations: **160** (3 units each). Thus **980 physical action cost units**, with action costs **simulation-assigned**, not measured joules or elapsed time. Raw sensor reads: **6,370 bits** in active verification, excluding the separately simulated naive control and earlier sensor calibration. Source conceptual learning and calibration are not free.
- In the honest case the learner spent **80 physical action units** across five seeds, versus **200** in either recoverable single-root corruption case. It spent additional actions *only after a conflict*. This does not prove global experiment optimality.
- Compact memory: four Boolean target cells, four Boolean audit cells, a transient one-cell pending decision, SHA transcript digest, provenance references and counters; **no old feature/label example history**. Fixed-size state still depends on the manually bounded four-cell grammar.

## Mechanistic interpretation and limitations

- The two physical readings from one processor are only **one trust-root vote**. An independently calibrated flow-effect witness supplies a second, and a separately powered vibration-effect witness is requested only if they disagree. This is **active falsification of a claim by consequences**, not simply adding a redundant label from a second teacher.
- The consequence mapping was itself learned from controlled experiments with **known binary outcome labels**. The student still starts with named interventions, binary features, truthful calibration for those consequences and asserted provenance. All formulas remain in the evaluator-only study. Calibration errors, actuator failures, false root metadata, time-varying effects and coordinated attacks remain fundamental risks.
- The 2-of-3 rule needs **at most one faulty independent root group**. Two corrupted groups can make the wrong interpretation appear to be the majority. If roots share a concealed parent, a manifest alone cannot recover the truth. More repetitions of the same compromised data cannot resolve this; an additional genuinely independent anchor or explicit abstention is needed.
- The fixed eight-feature synthetic world, Boolean four-cell concept, small public seed count, deterministic low noise, preregistration informed by developmental seeds, and separate physical mechanisms hand-designed for discriminating outcomes restrict external validity. **No neural training, no natural-language or visual understanding, no self-discovered intervention semantics, no Foundation V1 gate adjudication.**
- The tests were run against a local *research slice* with selected prior modules from archived bundles; no complete original Mentra repository checkout or GitHub Actions CI was run.

## Verification and artifacts

- New targeted tests **19/19**; previously existing provenance tests **13/13** and causal-evidence tests **18/18**; **50/50 scoped tests passed** both before and after the fresh-seed run.
- Raw unedited per-trial record: `docs/research/CAUSAL_TRIANGULATION_V3_FRESH_RESULTS_2026-11-09.json`.
- Development record: `docs/research/CAUSAL_TRIANGULATION_V3_DEV_RESULTS_2026-11-09.json`; pre- and post-test logs in the reproducible bundle.
- GitHub change scope: additive on Concept Formation draft PR #26; frozen Foundation V1 thresholds unchanged and no merges. Prior negative experiment verdicts remain in place.

**Next research gate:** discover a new independent consequence mechanism and verify its provenance/behavior from experience, rather than assuming the researcher has supplied two functioning independent witness families. Without independent evidence, the correct result is uncertainty—not a synthetic guarantee of truth.
