# Mentra Concept Reuse V1 — prospective public-synthetic replication protocol

**Dated 2026-11-09. Protocol and exact research source code must be committed before any replication-seed scoring.**

This is an additive, standard-library-only research exercise on the Concept Formation draft branch, separate from frozen Foundation V1 and closed arithmetic PR #25. It requires no neural optimizer, GitHub Actions, or new Foundation permission. It **does not** test natural-language meaning, autonomous feature invention, causal semantics, or a sealed terminal benchmark.

## Question

Can a learner reuse one previously learned, frozen **concept** to learn two related concepts from fewer *new target labels* than a raw-feature learner, without rehearsing old observations or changing its prior concepts?

The relevant source must be **selected from three previously learned sources** using only new target feedback. The teacher supplies named Boolean features and binary target outcomes. The target learner is not told which source or raw property is relevant.

## Mechanism (fixed before the prospective run)

- Eight observable binary features `a` through `h`; 256 distinct configurations. No object identifiers or raw-example history stored in the learner.
- Three source concepts independently trained on **80 source configurations each**: parity of `(a,b,c)` (useful), parity of `(e,f,g)` and parity of `(b,e,h)` (unrelated). All have externally provided labels. Three-source pretraining cost: **240 supervised label presentations**, or **80** if only the useful source is counted; report both, with the 240 total as the fair portfolio cost.
- Two new concepts in sequence: **target1 = source(a,b,c) AND d**; **target2 = source(a,b,c) XOR h**. Target truth functions live only in teacher/evaluation code, never in `mentra/concept_reuse.py`.
- Split 256 configurations by SHA-256 of frozen `MENTRA_CONCEPT_REUSE_SPLIT_V1|2026-11-09`, seed and feature vector: **80 source**, **48 target1**, **48 target2**, **80 held-out**. Each partition is strictly disjoint; target2 must never replay target1's feature vectors.
- `ConceptReuseLearner` maintains one two-feature aggregate composition candidate for each source concept × each of eight raw features: **24 candidates** and **432 fixed target count slots**. A candidate must have at least 16 target observations, each of four pair contexts observed ≥2 times, and no contradictory feedback for its projection. For a definition/prediction to be released, **all supported candidates must agree on all 256 unlabeled feature combinations**; otherwise abstain. Sources remain immutable and version-fingerprinted.
- Negative arm: the same target learner provided **only two unrelated pretrained sources**; no useful `parity(a,b,c)` source.
- Scratch arm: `StreamingConceptComposer` on all eight raw features, with max interaction arity four and the same minimum support and observation count. Its hypothesis capacity and state size are different, **not matched-parameter controls**; account for this explicitly. It may abstain due to lack of support, rather than return an incorrect answer.
- Fixed target checkpoints: **16, 24, 32, 40, 48** new feedback presentations per target. Each checkpoint evaluates all 80 unique held-out configurations, separately recording full-grid correctness, coverage and selective accuracy. No checkpoint affects sample order, stopping, thresholds, or test selection; all tasks use all 48 target training rows.
- Source retention: compare exact frozen source snapshot hashes before and after both target tasks and read-only predictions on all 176 non-source inputs. Retention of target1 itself is assessed before and after target2; no prior raw examples replayed. This is **structural retention due to frozen independent models**, not proof of neuronal continual learning.
- Persist and reload source and target evidence snapshots; no raw-example arrays included. Count all three source pretraining streams, both target streams and the **fixed slots**, which may exceed scratch-only costs.

## Evaluation plan and decision rules

- Development seeds **6801, 6802, 6803** were previously inspected and used to implement this mechanism. They are **not held out**; earlier exploratory seeds 6804–6807 were also inspected.
- New public prospective replication seeds **7301–7305**. Do not inspect their outputs before committing protocol, source implementation and unit tests. They are **not cryptographically secret**, so this remains developmental replication, not confirmation.
- Main descriptive feasibility signal: at least **4 of 5 replication seeds**, both target tasks achieve **80/80 covered and correct** by the 32-example checkpoint, with the selected reference being the useful prior concept. No source or earlier-target mutation; no replay in all five.
- Compare exact per-seed sample budgets against scratch and unrelated-source arms, including *right-censoring* when an arm does not achieve full covered mastery by 48. **Never substitute the cap as an observed acquisition point**.
- Report every seed and target, all checkpoints, even if the hypothesis fails. No hyperparameter/source-pool changes after results, no selective early stopping. Separate marginal target label cost from cumulative pretraining + target cost. Stronger broad understanding claims are disallowed even if this synthetic transfer gate passes.

## Data/code locking

Pre-run exact local source SHA-256:

- `mentra/concept_reuse.py`: `a911ac11113242a30acefde85267ebaf59cc78e28a419abf74234a17265532f5`
- `mentra/concept_reuse_study.py`: `d72fa337065a2fca92d9e63af08d997fc4bcab208b40da438944b0cf57058e60`
- `tests/test_concept_reuse.py`: `903271f3b630362a8f33e9255b9443f2febaf6d4f2d17e84c9705c26d88f127b`

The existing frozen Foundation threshold Git blob must remain `9e29c876ec584a629da3aa2fc056b532be0d47bf`. Exact Git blob hashes for the three new code files must match the locally executed bytes before prospective replication.

**Status at registration:** 12 targeted new tests passed on development source, 0 replication seeds scored, 0 neural optimizer steps, no Foundation changes.
