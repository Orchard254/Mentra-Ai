# Mentra V36 — causal structural learning and counterfactual falsification

**Date:** 2026-11-11. **Verdict:** `SYMBOLIC_CAUSAL_TRANSFER_DEVELOPMENT_SIGNAL`, `SHARED_NEURAL_ADAPTATION_NOT_TESTED`, `ROBUST_OUT_OF_FAMILY_REFUSAL_FAIL`, `FULL_BREAKTHROUGH_FAIL`.

This is a **new research branch of investigation**, following V35's limited three-readout/four-bit operator selection. It does not replace, reinterpret or overturn the V28 neural-retention failure or V46 negative transfer finding. Keep PR #26 **draft and unmerged**.

## Scientific hypothesis

A useful internal representation should support *intervention and counterfactual reasoning*, not just answer on training-correlated patterns. Can a learner discover structural causal mechanisms from strategically chosen experiments, reuse compact recurring mechanisms in later worlds, retain prior worlds without rehearsal, and recognize when its explanation may be wrong?

The resulting V36 model is **pure symbolic hypothesis elimination over an explicitly bounded generic Boolean-structural grammar**; it has **zero neural optimizer steps**. This is an exploratory reasoning-component prototype, **not** proof that the native MentraLM learned causal semantics or became generally intelligent.

## Predeclared environment and strong tutor assumptions

- **10 development seeds `55601`–`55610`**, with **5 sequential new worlds per seed** = 50 worlds. Each world has 7 binary variables, 3 exogenous roots and 4 endogenous structural mechanisms, or **200** target equations in total.
- The world generator independently rewires the two direct causes of each endogenous node within a known topological order. Each independent seed chooses a hidden set of 3 recurring binary truth-table mechanisms from a fixed 6-rule generator repertoire. The learner never receives this repertoire or named operators, but is told that a node depends on **at most 2 earlier variables**, and that variables are binary and feedback is exact.
- The **teacher is exceptionally powerful**: in a single labeled query the learner can independently clamp *all earlier variables* to chosen values and observe the current target node. Such surgical control is unrealistic in many natural environments and substantially simplifies causal identification. It is not equivalent to learning causal relationships from passive video or text.
- Candidate equations enumerate **every distinct Boolean truth function of zero, one, or two predecessor variables**. At target positions 3,4,5,6, this is respectively 38,70,112,164 functions, deduplicated by their full truth signatures. No explicit XOR/AND/OR names, bit mappings, or true graph edges are provided.
- The original learning policy maintains an exact-consistency version space, chooses each new teacher intervention by posterior-predictive entropy, uses 0.985 as a *heuristic, noncalibrated* stopping threshold after at least five queries, and allows 24 teacher queries per node at most. It stores inferred binary truth-table template counts as its transferable prior. The fresh control starts this prior from zero in each world, and a wrong-prior control deliberately shifts remembered template masks.
- **Holdout:** for each node in each world, 25% of all predecessor assignments (at least two) are withheld from teacher queries: 2,4,8,16 per node. Total distinct withheld local contexts are **1,500**. New multi-node intervention compositions (64 generated intervention scenarios/world, **3,200** total) independently evaluate the fully composed causal model. These compositions are newly generated rather than used for mechanism selection, though some individual parent configurations can overlap training configurations. Holdout truths are evaluated directly by the scoring harness, not requested through the learning-teacher interface.
- Previous world models remain immutable. After each new world, all old worlds are reevaluated on their fixed read-only counterfactual scenarios; their inference models are never trained further. **No old teacher-labeled rows are rehearsed**, only compact inferred equations and a bounded count of mechanism types are retained. This is **symbolic structural retention**, not proof of frozen-path or shared-weight neural retention.

## Full primary development results

10 seeds × 5 worlds × 64 composed intervention scenarios = **3,200** scored counterfactuals per arm. 200 independent node equations per arm. Each teacher query to an internal node is counted; all arms use the same world seeds and heldout definitions.

| Policy | Exact node equations /200 | Compositional intervention correct /3,200 | Heldout local contexts /1,500 | Actual node-specific teacher queries |
|---|---:|---:|---:|---:|
| Fresh active each world | 194 | 3,139 | 1,488 | 1,277 |
| **Reuse previous mechanisms, active** | **196** | **3,161** | **1,492** | **1,157** |
| Fresh random teacher queries | 194 | 3,139 | 1,488 | 1,616 |
| Reuse previous mechanisms, fixed-order queries | 185 | 3,025 | 1,434 | 1,983 |
| Wrong shifted prior, active | 190 | 3,084 | 1,475 | 1,258 |
| Reuse with additional invariance challenges | 196 | 3,161 | 1,492 | 1,470 |
| Fresh with invariance challenges | 194 | 3,139 | 1,488 | 1,530 |

Compared with scratch/fresh active, reuse saves **120/1,277 = 9.40%** teacher queries and yields **22/3,200 more** correct counterfactuals. Ten paired development seeds each saved 7–16 queries. A post-hoc seed-level bootstrap gave approximately **10.4 to 13.5 queries saved per five-world chain** (95% descriptive interval), while the counterfactual accuracy gain's bootstrap interval included zero. Do not regard 3,200 correlated counterfactual predictions as 3,200 independent source-world replications.

For reuse-active, combined teacher queries for the five successive *world indices* across ten seeds were **257, 226, 231, 222, 221**. There is useful amortization but **no strictly monotonic decrease** in each subsequent world. The prior can also be misleading: shifting it worsened equation recovery and counterfactual accuracy. The reusable learning is a symbolic inventory updated after each world, **not updates to a reusable neural substrate**.

The 196/200 correct equations were not 200/200 complete mastery, even though all old inferred world equations were retained exactly. Some worlds persistently retain the wrong rule. The original joint breakthrough therefore fails on acquisition, full correctness, open-world invention, shared neural plasticity and progressive cost gates.

## Passive correlation control

A noninterventional learner received **24 natural observational episodes per world** = 1,200 observation episodes, each revealing **all 7 variable values** (8,400 observed variable values). It has the same bounded grammar and known topological order, but cannot clamp internal variables independently. It recovered only **113/200** exact node equations and scored **2,960/3,200** on newly composed interventions. This supports why interventional information matters. **Important comparability caveat:** one passive episode reveals seven simultaneous values while one active surgical query returns one selected target outcome; the types of teacher feedback are different, so these are not an apples-to-apples sample-complexity comparison.

## Out-of-family failures and counterexample-search diagnostic

A deliberate stress experiment replaced a generated two-cause equation with a *true three-parent* rule, while the learner's grammar still allowed no more than two. Each combination of four functions × four endogenous targets × ten development seeds was tested, **160** out-of-family cases.

| Three-parent family | Ordinary learner detected out-of-class /40 | Challenge-augmented learner detected /40 |
|---|---:|---:|
| Three-bit parity | 0 | **40** |
| Three-bit majority | 0 | **9** |
| Three-bit AND | 1 | **6** |
| Three-bit NAND | 1 | **6** |
| **All four** | **2/160** | **61/160** |

The extra challenge probes deliberately flip one *supposedly irrelevant* variable while holding other inputs fixed. They expose parity's spurious two-variable explanation, but are **not a sound certificate that a third cause is absent**. Conjunctions and majority depend on special configurations not always reached by a single such pair. The original learner also erroneously reported a unique **within-grammar** explanation on out-of-family problems. The status was renamed from `identified_exactly` to `unique_within_assumed_grammar` to avoid false epistemic certainty.

For known in-scope worlds, challenge-augmented reuse spent **1,470 vs 1,157** queries (+27.1%), with **no improvement** in heldout or counterfactual accuracy. Candidate-verification CPU also increased. A real successor needs a structured alternative-explanation generator with calibrated refusal under insufficient evidence; do not call the current out-of-family detector reliable.

## Reproducibility, integrity and current limits

- **20/20 focused V36 tests passed locally**. Combined with the previous V32–V35 test subset, **55/55 local integrated tests passed** under Python 3.13.5. V36 requires only the Python standard library; the older V32–V35 modules use local, functionally reconstructed PyTorch dependencies, so **full original repository CI has not run**.
- Tests include explicit protected-seed rejection (`55701`–`55705`), separated teacher/test interfaces, immutable prior model retention and read-only old-world evaluation after every stage, a deliberately corrupted old-world model that fails retention auditing, strong passive-vs-surgical control isolation, and correctly reported failure to reject majority3.
- Developer seed results and thresholds have been observed and were used to debug the tester, so none of these seeds should be presented as a prospectively sealed confirmation. Protected V36 seeds `55701`–`55705` were **not** run.
- Total optimizer steps and neural training-label presentations here are both **zero** because the algorithm is symbolic; *teacher causal queries*, candidate evaluations, CPU processing and stored equations/templates are its real costs. Every world retains four learned equations (20 per completed five-world chain), plus at most 16 template-count integers. Full Python object memory and simulator complexity are not currently normalized across model families. Timed inference CPU excludes some setup and scoring overhead.
- The resulting knowledge is binary and simulator-bound. It does not reason from natural language, discover unknown variable sets or topological order, learn noisy dynamics, acquire unbounded grammar or adapt native Transformer shared weights. It remains a synthetic causal proof-of-concept.

**Raw evidence SHA-256:**
- Full seven-policy development: `f15b60b9cd56bc649795ee9cd47480bb3d9824998a86c91660ea69403f262d2e`
- Passive and 160 out-of-family controls: `6053632a73ea0bd05eae0531da602e34a1f9ca686c47f13081ce404960754044`

Raw JSON, local test logs and a self-contained execution bundle are retained in the generated evidence ZIP rather than adding over a megabyte of raw data to the Git history. Repository includes source, regression tests, benchmark runner and a small deterministic summary. Execute:

```bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_causal_world_v36.py' -v
PYTHONPATH=. python -m mentra.causal_world_v36 --output /tmp/v36_dev.json
PYTHONPATH=. python scripts/benchmark_causal_world_v36.py --output /tmp/v36_controls.json
```

## Next hypothesis

The missing capability is **model criticism**: form broader competing causal explanations (possibly three or more parents), design interventions that discriminate them, and *abstain* rather than silently overfit when untested alternatives remain viable. Separately, train a neural encoder that maps imperfect raw observations into candidate variables; then keep the symbolic causal evaluator as an audit/teacher to measure whether a neural representation learns to generalize mechanisms. Future experiments must stop treating exact synthetic interventions as if they were general environmental understanding. Freeze the design and controls before any independent sealed-seed adjudication.
