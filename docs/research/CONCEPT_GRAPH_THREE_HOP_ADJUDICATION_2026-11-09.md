# Mentra Concept Graph V1 — three-hop knowledge reuse adjudication
**2026-11-09 · Verdict: SYNTHETIC_THREE_HOP_COMPOSITION_FEASIBILITY_PASS**

This is a strong **mechanistic synthetic result**, not an OpenAI/LLM language-understanding breakthrough, and not Foundation V1 certification. The user's north star is accumulated understanding that enables new concepts. We measure one narrow, falsifiable portion of that goal: three consecutive learned concept compositions with explicit source selection, no raw-example replay, preserved earlier concepts, novel heldout inputs, and negative controls.

## Pre-registration and provenance

- The preregistration `CONCEPT_GRAPH_THREE_HOP_PREREG_2026-11-09.md`, code, ten graph tests and local CPU driver were **committed and blob-verified before any replication seeds were evaluated**. Each Git blob matched the exact locally tested bytes. The original 57 Concept tests and 10 new tests passed when run as separate modules; combined monolithic execution timed out, so no unsupported full-checkout claim is made.
- Three inspected development seeds: 7821–7823. Five **fresh publicly prespecified** replication seeds: 7931–7935. Their input feature roles were independently permuted, and 256 Boolean configurations per seed were divided into **80 distinct source observations, 40 target1, 40 target2, 40 target3, and 56 strictly disjoint evaluation configurations**.
- Model: CPU-only standard-library streaming sufficient-statistic composition, no optimizer, gradient, pretrained language model, real-language parser, neural parameters or human-coded task selector. The feature vocabulary, teacher labels, two-node Boolean grammar, and finite eight-bit world were predefined. Full input domain was enumerated without target labels to reject conflicting candidate explanations.
- Source candidates: three separately pretrained and frozen 3-feature concepts. Target learner searches **all 2-node pairs** among raw properties and all available frozen concepts. Learned target1 is frozen and becomes available to target2. Learned target2 also becomes available to target3. Earlier source data and earlier target inputs do not appear in new optimizer batches (there are no optimizer batches) or new target observations.

## Results, all five fresh seeds

| Seed | Target 1 first full checkpoint | Target 2 | Target 3 | Three-stage chain | Missing-prior / raw-scratch / misleading-prior controls |
|---|---:|---:|---:|---|---|
| 7931 | 24 | 24 | 24 | PASS | No full mastery |
| 7932 | 24 | 24 | 32 | PASS | No full mastery |
| 7933 | 24 | 24 | 24 | PASS | No full mastery |
| 7934 | 24 | 24 | 24 | PASS | No full mastery |
| 7935 | 24 | 24 | 40 | PASS | No full mastery |

- Each checkpoint requires **all 56 previously unseen feature configurations predicted correctly and 56/56 covered**; not just selective accuracy. All 15 target-stage checkpoints achieved 56/56, for 840/840 total *at the first fully mastered checkpoints*. Mean first full checkpoint **25.6 observations**. All arms actually consumed the full 40 labels per target, irrespective of whether mastery happened earlier.
- The target learner selected the two needed prior concept nodes for target1; the learned target1 plus the correct raw feature for target2; and learned target2 plus the third prior for target3—across all feature-position permutations.
- **15/15 missing-prior controls and 15/15 raw-feature scratch controls failed to certify mastery by the 40-label cap.** This does not establish their true acquisition cost above 40; those outcomes are **right-censored**, not zero conditional accuracy.
- A plausible but incorrect frozen target1 (OR instead of XOR of the same two learned sources) led to **0/5 supported target2 solutions**. The wrong-prior learner abstained on all 56 heldout inputs per seed. This is a controlled incorrect-source negative test, not a general misinformation detector.
- Three sources and two preceding target snapshots remained exactly unchanged while each new concept was learned. State snapshots can be restored and preserve heldout predictions. **The learner does not save raw observed example rows.** It maintains compact 2-node evidence counts and a source-linked concept DAG. The implementation still caches **all 256 unlabeled configurations** to verify equivalence and therefore is not a scalable model of open-world input.

## Actual cumulative resources

**Per seed:** source training cost 3 × 80 = **240 supervised labels**; three target-learning stages consume **40 + 40 + 40 = 120 additional supervised labels**; total **360 supervised label presentations**. Across five seeds: 1,800. The false-prior stress arm additionally receives 40 synthetic incorrect labels per seed, reported separately and excluded from the main pipeline count. Source-learning cost is never hidden. No claim that cumulative cost beats scratch is justified: scratch at a 120-label cap lacks the richer hypothesis class and was right-censored. Source and target models have distinct frozen states; no proof of anti-forgetting under a **shared updated** neural representation.

Each target tracks all pairwise node marginals, independent of the *number of labeled observations*: stage1 55 candidate pairs (990 count slots), stage2 66 (1,188 slots), stage3 78 (1,404 slots). **This is not bounded across number of concepts:** new sources increase pair count, and the current JSON serialization embeds earlier source snapshots recursively, duplicating ancestry. That storage/recomputation scalability issue is an outstanding engineering blocker. Total local run wall-time summed across seeds ~46.55 seconds, measured on Python 3.13.5 with CPU-only execution and excluding the separate source-blob/test upload phase.

## What this does and does not establish

**Supported:** In a finite synthetic property world, a learner can combine learned predicates, turn the result into a reusable predicate, and chain that reuse multiple times. It can choose relevant prior concepts from alternatives, retain earlier knowledge by immutable snapshots, and reject unsupported/wrong-source compositions within its fixed grammar. This is a concrete reusable-knowledge mechanism, not an example lookup system.

**Not established:** Understanding ordinary-language words, real causal mechanisms, grounded object properties, autonomous feature discovery, new operators beyond the two-input Boolean grammar, independent hidden terminal generalization, efficient cumulative learning against an equally expressive scratch baseline, or a shared model that learns and retains many skills without rehearsal. An internal definition that predicts heldout synthetic outcomes is *operational*, not a test of subjective or general semantic meaning.

**Next priorities:** (1) normalize ancestry into a content-addressed **concept DAG** with bounded per-node state and no copied ancestor snapshots; (2) introduce genuinely new tasks/operators beyond two-node Boolean grammar and independent label/feature interventions; (3) compare equal-capacity controls and full cumulative costs with an external, genuinely withheld terminal set. Do not change frozen Foundation V1 thresholds or rewrite historical results. Keep Concept Formation PR #26 draft pending broader validation.

Raw checkpoint data, seed-specific feature permutations, source selection, and resources: `CONCEPT_GRAPH_THREE_HOP_RESULTS_2026-11-09.json`.
