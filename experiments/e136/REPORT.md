# E136 — Can a learner discover reusable relationships by revisiting observations?

**Study date:** 2026-11-14. **Disposition: research-only, preregistered gate FAILED.** This is an independent experiment, not the official Mentra Academy learner. Original `main` and previous accepted weights were not modified.

## The question from Mentra's design discussion

After first encountering a sentence, should Mentra revisit its previously observed information, compare repeated parts, and **learn connections across observations** before it tries to answer questions? The hypothesis is that this second pass builds more reusable representations than repeating next-token practice alone.

## What was actually tested

We isolated the *cross-observation representation-learning* mechanism, rather than claiming to already understand written sentences. A synthetic generator produced 12 different worlds. Each world contained **32 invented entity names** divided into four unknown categories, and **224 varied, grammatical sentence observations** with seven relation/property facts per entity. Some class-specific patterns recurred (e.g. `drinks water` and `has hooves` for the same latent group); some were intentionally shared across categories (`is near water`, `is painted green`, `is found on a farm`); incidental facts were included. Harder entities had two class-informative facts and four cross-category facts. The learner was not given the hidden class labels for 24 entities in each world.

**Major limitation:** The generated sentence was mechanically canonicalized using known generator metadata into `(entity ID, relationship/property ID)` *before neural learning*. The model trained on those IDs, not raw English, grammar, role boundaries, or a learned word parser. The world generator's four category labels were used only to establish two known category anchors per group during evaluation and to score heldout predictions. This experiment does NOT demonstrate that Mentra itself learned which text means `type of`, nor that it could understand a new sentence or create a new neuron on its own. It establishes a much narrower possibility: linking previously recognized fact tokens can improve relational transfer.

### First phase: observation-only

The same 24-dimensional neural feature-embedding architecture learns to recognize each recurring property identifier using ordinary feature-reconstruction prediction. These stable original representations are preserved and each branch works on its own independent copy. Neural training sees **no category membership labels**.

### Second phase: compare observations

The consolidation branch receives distinct fact pairs found on the **same entity** in its earlier observations and learns to predict whether two fact representations recurrently co-occurred. This is **self-supervised**: same-entity fact pairs and unobserved pairs provide learning signals, not labelled categories. It modifies a provisional copy of feature embeddings. Category classification then compares an unfamiliar entity's average fact embedding to two exemplars per category.

**Controls:** (A) observation-only frozen representations, (B) equal-budget extra single-fact training, (C) shuffled relation-pair training preserving many token frequencies while breaking pair identity, (D) direct fact Jaccard and inverse-frequency weighted overlap. The same observations and entity/category layouts are used for all methods. Three optimization seeds were tested per 12 independent world layouts (36 runs per arm, 864 hidden-entity predictions per arm). The worlds reuse the same *feature catalogue* and grammar styles, so this is not an independent language-domain test.

## Main corrected results

| Method | Correct /864 | Accuracy | Standard entities | Harder entities |
|---|---:|---:|---:|---:|
| Observation-only neural | 727 | 84.14% | 91.67% | 69.10% |
| Extra single-observation practice | 737 | 85.30% | 93.06% | 69.79% |
| Shuffled-pair second phase | 784 | 90.74% | 97.22% | 77.78% |
| **Actual cross-observation consolidation** | **817** | **94.56%** | 99.65% | 84.38% |
| Simple Jaccard fact overlap | **834** | **96.53%** | 99.48% | 90.62% |
| Weighted fact overlap | **834** | **96.53%** | 100.00% | 89.58% |

Exact standard/hard split, per-seed scores and every case are in `SUMMARY.json` and the full archive's `RESULTS.json`.

**Paired improvements:** consolidated vs observation-only **+10.42 percentage points** (12-world bootstrap 95% interval +8.68 to +12.27); vs same-budget extra practice **+9.26 points** (+7.52 to +11.11); vs shuffled-pairs **+3.82 points** (+2.55 to +5.09); vs Jaccard **−1.97 points** (−3.82 to −0.12). These bootstraps sample worlds, not individual predictions; they are exploratory, not an external estimate of human-language competence.

This shows that comparing facts across observations adds useful signal beyond single-fact practice; the paired-world improvement was positive in all 12 worlds against observation-only and extra practice. **But** shuffled pairs improved strongly too, so not all of the gain is attributable to *genuine relational co-occurrence*. The neural method also remained less accurate than direct overlap.

## Evidence: what changed inside the neural representations?

A post-primary, no-retraining probe compared average cosine similarity of category-specific feature vectors in saved world 0 across three seeds. Before consolidation, the average within-category minus between-category similarity separation was about **0.033**. After genuine pairwise consolidation it became about **0.281**, versus about **0.115** after shuffled-pair training. Because the true classes were revealed only for *this audit*, these measured groups do not mean the model was supplied classification labels for training.

Another post-primary probe deleted facts from world 0, retaining all other data and trained parameters. Across 72 seed/entity cases, the consolidated model was correct on **69/72** full representations. Removing *two class-specific observations* reduced this to **56/72**, while removing *two shared observations* left **70/72** correct. Removing incidental single observations left **68/72** correct. This supports reliance on informative repeated properties in this controlled representation, not necessarily in raw language.

Example invented entity `gvdcdr` had only `parks indoors`, `carries goods` as vehicle-associated observations along with incidental location/observation details. In world0 seed31, observation-only incorrectly returned **animal**, but consolidated returned **vehicle**; Jaccard also returned **vehicle**. This particular case illustrates benefits of feature association, not new semantics.

Another hard entity `kcfplq` had `has roots` and `absorbs water` along with mostly shared context. The consolidated model under seed31 predicted **plant**, but under seed37 incorrectly predicted **vehicle**. This shows the remaining seed sensitivity and uncertainty.

## The preregistered qualification gate

The protocol, committed to GitHub **before any learning**, required a five-point advantage over observation-only, equal-budget extra exposure, **and** shuffled-pair control; old feature recognition losing less than five points; within five points of Jaccard; and improved performance for at least two seeds.

**The shuffled-control requirement FAILED: +3.82 points is below the required +5.** Every other numerical gate passed. Therefore **E136 is NOT qualified**. This is not repaired by a new threshold or retrospectively calling the shuffled baseline invalid.

Feature-ID recognition remained **100%** in all compared trained copies. This is a narrow identity-retention measurement, not proof of continual-learning stability under successive domains, nor evidence that the original stable Mentra weights were altered or recovered. The original model remains untouched.

## Data-construction correction

The first run had several grammatically incomplete synthetic surface forms. We preserved all initial raw outputs and weights under `initial_run_a0/`. Before rerunning, the wording-only amendment was committed at GitHub commit `c82416c965c4864a4c82b6bb7ea271114f8aa997`. Examples fixed include `found on farm` → `is found on a farm` and `drives roads` → `travels on roads`. No architecture, examples per entity, category structures, seeds, training-budget, score, acceptance criterion or control was changed. **All numbers in this report use the corrected run.** Because canonicalized feature IDs were the training inputs, grammar alone was not learned even in the corrected experiment.

## Reproducibility and scientific bounds

Focused tests: **8/8 passed**. All **9/9** representative saved PyTorch checkpoint binaries and every prediction in `RESULTS.json` reproduced byte-for-byte on a full second 12-world×3-seed rerun; the summary was identical excluding its runtime field. Detailed SHA256 checks are in `REPRO_AUDIT.json` and archive manifest. No hosted GitHub CI/full repository integration tests were run; no merge or Academy promotion.

This is a **synthetic self-supervised relationship-embedding pilot**, not free-form sentence comprehension, no learned grammatical decomposition or relation parser, no multi-step logical reasoning, no permanent new neuron formation, no category/animal semantics, and no solved catastrophic forgetting.

## Next architecture question

Can a *learned* context-decomposition stage extract the reusable relation and entity roles from varied natural-language sentences, feed them to a provisional comparison memory, and use the resulting connections without hand-written tuple extraction? The crucial tests will be unfamiliar grammar, reversed roles, negation, and facts that are shared incidentally but do not justify category identity. Such a test must keep strong overlap/graph baselines and identify which evidence caused a prediction.