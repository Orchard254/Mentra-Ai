# Mentra Concept Reuse V1 — prospective public-seed replication result

**2026-11-09 · Verdict: SYNTHETIC_REUSE_FEASIBILITY_PASS, not Foundation certification, not semantic understanding.**

## Integrity and exact study

The protocol `CONCEPT_REUSE_V1_PREREG_2026-11-09.md` and the three locally tested source/test files were committed and Git-blob-verified before any fresh-seed result was scored. Previous inspected development seeds: 6801–6807; new, prospectively fixed **public** seeds: 7301–7305. These are not sealed, and the synthetic task family and teacher formulas are known to the study author.

The three source tasks were learned from **80 feature vectors each**, using teacher-provided binary outcomes. Sources were frozen and version-fingerprinted. For each source, a read-only evaluation of the other **176** unique feature vectors scored **176/176**. The target learner received three frozen source prediction interfaces, but **not** an indicator of which source or raw property mattered; it maintained 24 two-feature aggregate candidates and withheld a definition until all supported candidates agreed across the unlabeled 256-state synthetic domain.

Two *different* related target tasks were then trained sequentially from **48 distinct new vectors each**, disjoint from one another, the source training and the **80 input-vector heldout evaluation set**. Task 1 used source-derived conjunction with a new property; Task 2 used source-derived XOR with a different property. A raw-feature `StreamingConceptComposer(max_arity=4)` and an unrelated-source-only composition learner received the same target feedback count. Their representation capacities, saved-state footprints and prior training investments are not matched; these are mechanistic controls, not a parameter-matched neural comparison.

Fixed checkpoints (no result-selected stopping): 16, 24, 32, 40 and 48 observed target labels. An arm reaches *reported full mastery* only if it emits 80 predictions and all 80 are correct on heldout at that checkpoint. When this does not happen by 48 observations, the acquisition point is **right-censored**, NOT counted as 48 or as an observed learning time. All arms still receive the full 48 target labels in every run. Evaluation uses teacher answers only in this standalone study module, never in the learning module.

## Measured first fully correct, fully covered checkpoint (new target labels)

| Replication seed | Task 1: reuse | Task 1: raw scratch | Task 2: reuse | Task 2: raw scratch | Unrelated-source control |
|---|---:|---:|---:|---:|---|
| 7301 | 32 | 48 | 16 | >48 (censored) | Both >48 (censored) |
| 7302 | 16 | >48 | 16 | >48 | Both >48 |
| 7303 | 24 | >48 | 16 | >48 | Both >48 |
| 7304 | 24 | >48 | 16 | >48 | Both >48 |
| 7305 | 16 | >48 | 16 | >48 | Both >48 |

**At the final 48-label checkpoint:** reused prior concepts reached **80/80 on all 10 target runs (800/800 total heldout predictions across 5 seeds × 2 tasks)**; raw scratch reached full mastery in **1/10** and was right-censored in 9; unrelated-source composition **0/10**. The reuse learner independently selected `concept_parity_abc` in all ten runs. Every reuse mastery checkpoint was at or before 32 labels; mean checkpoint = **19.2** new target labels, task 1 mean = **22.4**, task 2 mean = **16.0**. These are checkpoint-grid measurements, NOT precise per-example acquisition times or statistical proof of robust transfer.

**Retention:** all three frozen source snapshots were bitwise unchanged after both target tasks. The saved first target's exact state hash and heldout predictions also stayed unchanged while learning the second task. No target 1 training vectors were replayed into target 2, and neither target trained on any of the source vectors. Since sources and targets have separate immutable state, this demonstrates **structural isolation**, not an independently learned anti-forgetting mechanism.

## Full learning and resource cost, not just attractive marginal cost

For **each** replication seed, all three source concepts consumed **3 × 80 = 240** supervised label presentations, followed by **48 + 48 = 96** fresh target labels: **336 cumulative label presentations** for the actual 3-source portfolio. The subset of one useful source plus the targets is **80 + 96 = 176**, but this excludes the two irrelevant pretrained sources and is NOT the actual total for the automatic-selection experiment. Two scratch-only targets would consume **96** labels at the same cap but mostly fail to achieve full covered mastery; their true learning cost beyond the cap is unknown. Source pretraining and developmental scoring must not be hidden or discounted.

Target aggregate storage is **24 × 18 = 432 scalar count slots per new target**, independent of number of training examples. The three frozen source models together maintain **3 × (577 Bayesian scores + 1,154 composition counts) = 5,193** scalar score/count slots, excluding monitor counters and metadata. Two 4-arity scratch composition models use **2 × 3,394 = 6,788** count slots; these footprints are not a fair neural parameter or runtime comparison. No training tensors, object histories, complete example rows or prior target vectors are saved inside the models.

Five per-seed runs completed separately after a combined driver exceeded its execution window. They produced the exact five prescribed seed records, each saved, then aggregated without changing code or thresholds. Sum of per-seed local wall times reported by those records: approximately **34.05 seconds**, inclusive of teaching, development scoring and state checks, not a comparable per-arm runtime benchmark. The **57/57 scoped local Concept tests passed**, standard-library Python 3.13.5, prior to the fresh replication. The local workspace does not reproduce a full checked-out Mentra package; GitHub Actions wasn't used because credits were unavailable.

## Scientific boundaries and next gate

- The teacher specified **all eight Boolean observable feature meanings** and supervised every label. Prior concepts were learned as explicitly synthetic Boolean functions. No raw-language grounding, perception, new sensory feature invention, causal identification or true open-world knowledge was demonstrated.
- The search architecture is pre-engineered: **one existing concept + one raw property** with a two-input DNF composition. The synthetic targets were selected to fit this family. The safety check enumerates all **256 unlabeled combinations**, an approach not scalable to unbounded language or the physical world.
- “Concept selection” is learned from target feedback, but the library of three available frozen concepts and the feature vocabulary were supplied. This is **not** autonomous source knowledge creation or broad concept discovery.
- The development examples were used during mechanism design. Five new seeds are prospective relative to that design but public and within the same synthetic world; the results remain exploratory replication, not independent sealed confirmation.
- The source-frozen state prevents forgetting by design; it cannot establish that a *shared, updated neural learner* preserves older concepts without rehearsal. Its next challenge is new concepts that **cannot** be represented as a simple source+one-feature composition, with explicit detection of misleading confidence and fair pretraining/cumulative cost comparisons.

**Decision:** keep the mechanistic reuse prototype as a supported, narrow research result in draft PR #26. Do not merge it into Foundation or claim general semantic understanding. Next proposed study should test whether the learner can discover the *form* of useful compositions and their dependencies in a richer world with independently withheld novel target families; evaluate source reliability and cross-domain transfer, not only deterministic in-class Boolean tasks.
