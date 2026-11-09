# Mentra Concept Formation: content-addressed DAG adjudication
**2026-11-09 · SYNTHETIC_COMPACT_DAG_FEASIBILITY_PASS · not general semantic breakthrough**

## Why this experiment matters

The previous three-hop Concept Graph learner learned a target from two prior concepts, then a second target from the newly learned target and a property, then a third target from the second plus a different prior. The previous representation recursively embedded past learned model states, duplicating ancestry, which undermined the goal of accumulating compact knowledge rather than an ever-growing library of copies.

`mentra/concept_dag.py` changes the representation **without changing the learning question**. Each base concept has exactly one stored belief snapshot. A derived concept has one own evidence state (two-node marginal counters), a four-value Boolean operator, references to upstream nodes, and recorded immutable SHA-256 node fingerprints. Dependency structure is a DAG. It does NOT persist 256 input/output state tables or any raw observed examples. A snapshot can be reloaded and used to answer questions about every saved concept without retraining.

## Pre-registration, seeds, and setup

Protocol and exact source/blob-matched implementation committed **before** examining any replication outcomes: `CONCEPT_DAG_COMPACT_REUSE_PREREG_2026-11-09.md`. Inspected pilot seeds 8051–8052; prospectively fixed public seeds 8141–8145, all included. Each seed independently permutes the feature meanings and has 80+40+40+40+56 distinct Boolean input configurations (source, target1, target2, target3, heldout respectively). Three source concepts trained separately from 80 externally labeled observations each, then each target from 40 further distinct observations.

Same learner-grammar limit throughout: pairwise Boolean expressions over any raw feature or earlier frozen concept; important source pair never hardcoded into the learning interface. Full candidate-equivalence check enumerates the finite 256-state *unlabeled* Boolean domain. This remains a serious scalability limitation and a researcher-designed prior.

## Complete five-seed results

| Seed | Compact graph bytes | Sum of legacy nested target snapshot bytes | Relative size | Three target concepts |
|---|---:|---:|---:|---|
| 8141 | 135,048 | 551,673 | 24.48% | All 56/56 correct |
| 8142 | 135,115 | 552,294 | 24.46% | All 56/56 correct |
| 8143 | 134,994 | 551,466 | 24.48% | All 56/56 correct |
| 8144 | 135,034 | 551,693 | 24.48% | All 56/56 correct |
| 8145 | 135,062 | 551,468 | 24.49% | All 56/56 correct |

All **5/5 full three-stage chains passed**; all **15/15 target concepts** generalized at the fixed 40-example cap with 56/56 full coverage and accuracy per stage (**840/840 heldout predictions**). Mean first fully correct checkpoint: **26.13 new target observations**, among predeclared 24, 32 and 40. All main learner arms actually received 40 labels per target; early mastery checkpoint is *not* a claimed realized stopping cost.

Across seeds, the serialized compact DAG occupied **24.478%** as many bytes as the sum of the three previous nested target snapshots, corresponding to a **75.52% reduction on this specific storage measure**. Baseline metric is the sum of three independently saved recursive *target* states, whereas the new metric is one shared self-contained six-node registry; this deliberately measures ancestry deduplication. It is not a universal compression ratio or hardware memory benchmark. Because candidate pairs grow with available concepts, registry model state is **not** fixed-sized as knowledge grows.

The missing-required-source ablations and raw-feature-only scratch controls mastered **0/15 stages each** at the same 40-target-label cap. A missing mastery can be *abstention* and its acquisition beyond the cap is censored, not 0% conditional accuracy. These are non-equivalent-capacity mechanistic controls, not matched neural models.

The graph's SHA-256 node hashes, dependency hashes and saved evidence were verified on restoration, including recomputing the selected two-input truth-table operator from the saved sufficient statistics. Eight local targeted tests passed, including corruption attempts, dangling references, no-event-provenance correction refusal, exact 56/56 restored predictions and old concept hash retention. Neither GitHub Actions nor any neural optimizer was executed.

## Cost and interpretive boundaries

**Per main pipeline, per seed:** source labels 3×80 = **240**; target labels 3×40 = **120**, cumulative **360 supervised label presentations** (five seeds = 1,800). The separate legacy, ablation and raw scratch comparison arms also process target examples; their presentations cannot be disguised as additional independent evidence for the main learner. There is no evidence yet that this improves *total* sample complexity against a scratch learner with equal computational expressivity. The source concepts and derived targets are independently frozen; retention is structurally guaranteed, not a demonstration of neural anti-forgetting.

The study is fully synthetic with a fixed eight-feature Boolean alphabet, teacher-labeled functions, two-input Boolean operator grammar and publicly defined task construction. Feature-position permutations and strict train/heldout separation strengthen the test, but **do not** establish natural-language semantics, causal interventions, autonomous feature invention, robust beliefs about an unknown world, or a truly sealed terminal test. Unkeyed content hashes detect accidental tampering but are not authentication by an independent custodian.

**Decision:** accept content-addressed DAG and recursively learned concept reuse as a **supported synthetic mechanistic milestone**. Do not claim a broad semantic/AGI breakthrough, do not promote PR #26 into frozen Foundation V1, and do not change historical adjudications. Next proof requires unseen concept families and data modalities, noise/misleading feedback, a genuinely private terminal test, and fair cumulative-budget comparisons including representation-learning cost.

Full measured results and every seed/checkpoint: `CONCEPT_DAG_COMPACT_REUSE_RESULTS_2026-11-09.json`.
