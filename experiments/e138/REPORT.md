# Mentra E138 — Co-observation learns phrase equivalence, but not general pattern discovery

**Date:** November 14, 2026. **Status:** Research-only, NOT QUALIFIED. Preserve in draft. No Academy checkpoint, accepted skill, or E132–E137 weights modified.

## Owner's question and design choice
The owner delegated the next research direction and emphasized that frequency is an *attention signal*, while grammar, fact retrieval, learning relationships, and reasoning are distinct skills. We therefore isolated one necessary subskill: **can a neural representation learn that different sentence surfaces express one stable relationship when they are repeatedly observed as descriptions of the same event, with no manually supplied relationship label?** We explicitly did not optimize for grammar completion or category classification.

## Freeze chronology
- Original `PROTOCOL.md` written before training and full text committed at **`29c21273b034c9be1c9fca9985bec04eb7cbcf2c`**. Earlier first commit `583792...` had an inaccessible file-export placeholder and was corrected before training. The actual local protocol also exists in this archive.
- Original run trained three models at fixed budget; no test-based hyperparameter changes.
- Main results led to a **post-result** graph and shuffle audit. Its full plan was committed at **`d649d5c57841259265f07ce1cbe1374b798a2458`** before auxiliary controls ran. A separate neutral-prefix audit plan was committed at **`a467d03cf1684462728f1f54cc187d0673f29b67`** before that test ran.

## Input and learning mechanism
Six toy directional relations, each with four handcrafted English sentence forms (24 forms total); e.g. `X protects Y`, `Y is protected by X`, `X keeps Y safe`, `Y is guarded by X`. Other relations are `admire`, `follow`, `own`, `help`, `avoid`.

- **Training:** 540 events × three different statements each = **1,620 observations**. Each event has its own invented two-entity pair; each relationship's alternate phrasings appear across events.
- **No semantic relationship label** was given to the neural optimizer. Instead, the trainer was **given event provenance**, i.e. which three statements were observed together. It treated pairs of statements about the same event as positives, different events as negatives, and created counterfactual negative pairs by swapping the entity placeholders. The learner therefore receives powerful structured self-supervision. Different-event negatives have some accidental false negatives when the two events share a latent relation.
- **Entity identity normalization was programmed:** unique names are replaced by stable `enta` and `entb` placeholders sorted alphabetically. This is **not learned word/entity discovery**, and it removes new-name differences before the neural network sees them. No labels such as PROTECT were supplied to the model.
- Neural encoder: learned word embedding (48), bidirectional GRU (64 per direction), masked mean+max pooling, projection to unit 64-vector; compare two vectors using scaled cosine score. AdamW 800 steps with three independent seeds 17/29/41. **No new neuron birth, provisional-to-permanent synaptic updates, sentence generation, fact lists, or long-term memory consolidation** was implemented.
- **Evaluation:** unseen pairs of invented entity names, not unseen canonical phrases. 3,000 six-way matching prompts per seed; additional 1,200 queries each on wrapper changes, completely unobserved lexical paraphrases, role swaps, and negation. The labels of the relations are accessed by the evaluator only.

## Preregistered main comparisons

| Method | 3,000 six-choice queries, unseen names but familiar expressions | 1,200 novel wrappers | 1,200 entirely new lexical expressions | Role-swap 1,200 | Original negation 1,200 |
|---|---:|---:|---:|---:|---:|
| TF-IDF 1-gram | 12.20% | 29.92% | 13.50% | 0.00% | 10.75% |
| TF-IDF 2–3 gram | 15.63% | 16.25% | 15.92% | 5.42% | 5.50% |
| Neural seed17 | **100%** | 83.67% | **10.17%** | 100% | 79.75% |
| Neural seed29 | **100%** | 85.08% | **25.42%** | 100% | 66.33% |
| Neural seed41 | **99.73%** | 94.67% | **21.33%** | 100% | 72.75% |

Six-choice chance is 16.67%; the poor unseen-expression result is not evidence that the model forgot an established mapping—these entirely novel expressions were never exposed. They show the absence of a general open-vocabulary mechanism that could infer new relation expressions without supporting context. The original negation diagnostic used ungrammatical constructions (e.g. `enta does not admires entb`), **so those negation numbers are not valid evidence about logical negation**. Even by the original preregistered thresholds, the naive original comparison did not qualify on negation for seed29; regardless, the post-hoc controls below provide a stronger conceptual failure.

### What the auxiliary tests exposed

1. **100% of main test queries were already seen as normalized sentence types.** The entity names were new, but name normalization made the 3,000 queries exact repeats of 24 original wording templates with direction variations. Invented raw identifier overlap between train and test = **zero**. This test supports abstraction across names, but **not novel phrase induction**.
2. **Simple non-neural co-observation graph matched or exceeded the neural learner:** connect the three normalized phrases co-observed about each training event, and use connected components as a provisional association memory. This graph has **48 surface phrase nodes and 12 connected components** (= six relation patterns × two directions), discovered without semantic class names, and scored **3,000/3,000**, including no unknown queries or ambiguous ties. This is significantly cheaper than training GRU weights.
3. **Shuffle the experience links and learning collapses:** same architecture and 800 steps for seed17, but 'positive' pairs come from unrelated training events rather than the same event. It scored **0/3,000** on the six-choice matching test. The result is somewhat pathological due to mismatched positive-negative distributions; it shows reliance on co-view structure, not guaranteed semantic competence.
4. **Random untrained same architecture**, seeds17/29/41: **10.33%, 10.90%, 11.73%**; neural training is doing something nontrivial compared with random weights.
5. **Grammar-correct post-hoc negation test:** comparing the positive text against `it is not true that [positive]` yielded 97.83%, 95.08%, 99.25%. A more balanced `it is true that` vs `it is not true that` comparison yielded **96.08%, 94.58%, 90.50%**; however, the same models preferred the *unprefixed* fact over an innocuous neutral prefixed fact (`one witness said that`) **96.08%, 94.58%, 97.00%** of the time. This exposes a **generic phrase length/wording bias**, not clear negation reasoning. Cannot claim logical understanding.

## What legitimately worked
The model developed a distributed representation that linked several familiar phrase styles without receiving the hidden relation label. This depended on same-event grouping. It preserved *participant direction* after explicit counterfactual swap negatives. It handled modest new sentence wrappers moderately well. The observations confirm a feasible self-supervised primitive: **co-experience can train a sentence encoder to recognize recurring relationships when phrase inventory and participant normalization are controlled**.

## What remains missing
- Learner gets which utterances belong to the same event; that grouping is not independently discovered.
- A much simpler co-observation graph solved the main task perfectly. A neural network **did not add measurable value** for the test it nearly aced.
- Completely new ways of saying a relation could not be recognized without any exposure. The next mechanism should **provisionally admit** a new phrase when it co-occurs with known statements, inspect disagreements, and test it in different contexts, while keeping inference and observation distinct.
- Grammaticality, entity extraction, semantic relationship parsing, relation negation, multi-hop reasoning, factual knowledge, autonomous pattern creation, actual input memory consolidation and lifelong retention remain separate unproven capabilities.
- Only handcrafted toy sentences; no human-authored out-of-distribution evaluation.

## Reproducibility
- **9/9 focused tests passed**.
- A completely new run reproduced **3/3 model checkpoint SHA256 values and both primary result JSON files exactly** (`REPRO_AUDIT.json`: 5/5 matching). Auxiliary graph, shuffled training, neutral-prefix diagnostics and random baselines are included as raw JSON and runnable source.
- GitHub Actions or full repository CI were not run/verified, given previous account credit issue.

## Decision
**E138 NOT QUALIFIED.** Preserve as a research-only component. Next engineering hypothesis: memory of **provisional relation patterns** should record event evidence/provenance, detect multiple equivalent variants, consolidate only after independent recurrence, and test whether it improves predictions on **new paraphrase structures**, not just new names. Compare to the simple co-observation graph, raw TF-IDF, and explicitly label-shuffled controls. Do not claim neural intelligence if simple associative memory can do the job.