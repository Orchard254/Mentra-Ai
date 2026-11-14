# E137 — Pattern Formation Before Relationship Reasoning

**Date:** 2026-11-14  
**Disposition:** Research only; original qualification FAILED. Exploratory corrections improved results but have not exceeded a strong simple baseline. No accepted Mentra Academy checkpoint changed.

## Why this experiment exists

E136 appeared to support revisiting repeated observations, but its neural system was given externally canonicalized `(entity, feature)` IDs. That does not demonstrate *finding* repeated patterns in raw sentences. E137 isolates one lower-level issue: can a mechanism discover reusable units and role-like slots from raw observations, and does that improve later decisions?

This work is a **statistical/algorithmic pattern-induction prototype**, not a trained neural-network student. It is valuable as a falsifiable module specification and baseline. It must not be represented as neuron formation, true semantic comprehension or autonomous fact discovery.

## Pre-test protocol

`PROTOCOL.md` was committed on the isolated GitHub branch at commit `d1c54800395efe9833c278517e0827a5b5ba5914`, before running. It specified 12 synthetic worlds, 32 invented entities/world, 224 sentences/world, four hidden categories, two labeled anchors/category used ONLY for evaluation, 24 unseen-entity classifications/world, and comparisons with simple lexical and oracle feature baselines. It required >5 point superiority over BOTH raw lexical baselines, >15 over shuffled, >90% entity discovery and within 10 points of oracle. No post-hoc threshold changes.

### Input, formation and memory

The miner receives **only the raw sentence strings**; it does not get the generator's entity field, category, property ID or sentence template ID. It tokenizes into words (given word boundaries, no subword learning), then:

1. **Proposes interchangeable slots:** find 4–6-word windows in which one position varies while the other words recur in independent observations, e.g., `the * drinks water`. A candidate token must occupy at least two distinct recurring right-context frames before it is registered as an entity-like unit. This is not unrestricted syntax discovery.
2. **Proposes pattern motifs:** for each induced entity name, mine repeated two-to-four-word fragments just after its occurrence. At least two different entities must support a motif, and a simple compression-gain rule must accept it. First occurrences unsupported across entities are **provisional**, not permanently promoted.
3. **Scores class similarity:** compare discovered motif signatures of a heldout entity with two externally specified labeled anchor entities per category. No hidden category label trains the pattern miner.

Crucial baked-in restriction: the motif extractor mostly looks to the **right** of the identified entity, and synthetic sentence styles largely share `the ENTITY FACT`. This is not a general-purpose relation parser or true language understanding.

### Dataset and controls

Each world has 4 classes × 8 entities, with 7 statements/entity. Four common class-specific properties for ordinary entities (two for hard entities), plus shared/incidental properties. The generator has natural-language statements like `the pzyhbc drinks water` mixed with cross-class noise like `is noted by observer ...`. The detector is **never** shown the hidden entity-to-class assignments; the scoring code knows them to measure accuracy. The same catalog of English property phrases and latent groups is reused across worlds; only invented names, observed combinations and order change.

- `pattern_mdl`: original compressed overlapping motifs.
- `pattern_count`: same motifs, unweighted.
- `raw_unigram`: generic one-word TF-IDF over observed sentences containing each queried entity.
- `raw_2_3gram`: generic bigram/trigram TF-IDF.
- `shuffled_motifs`: destroys correct entity–motif alignment.
- `oracle_feature_jaccard`: upper-bound comparison using generator's true property IDs; **not** a learned capability.

## Primary preregistered results (worlds 0–11)

| Model | Correct /288 | Accuracy | Hard subset /96 |
|---|---:|---:|---:|
| Original pattern MDL | **197** | **68.40%** | 43 |
| Unweighted pattern count | 171 | 59.38% | 40 |
| Raw unigram comparison | **271** | **94.10%** | 79 |
| Raw 2–3-gram comparison | **265** | **92.01%** | 74 |
| Shuffled motifs | 82 | 28.47% | 26 |
| Oracle fact Jaccard | 277 | 96.18% | 86 |

- **All 32/32 identities were registered** in each world, mean precision/recall 100% *under the controlled grammar*.
- About **74 motifs/world** formed. Several included useful recurrent relations, e.g. `carries goods`, `drinks water`, `has wheels`.
- Critically, the repeated context `is noted by observer` appeared in **all 32 entities**, and its nested fragments (`is noted`, `is noted by`, `noted by`, etc.) counted separately, overwhelming rarer evidence.
- Equally importantly, `has hooves` appeared in **three different animal entities** in world 0 but failed the original MDL-acceptance threshold. A genuine informative signal was discarded for not repeating often enough.
- **Original acceptance gate FAILED.** Raw unigram retrieval was decisively better. This is a negative result, not an Academy promotion.

## One frozen post-result exploratory correction, before running fresh worlds

The additional plan was committed on GitHub as `EXPLORATORY_AMENDMENT.md` (complete version at commit `4158294ce1cc069b8188bccdc841931f70c6224c`). This was motivated by the primary failure and remains **post-hoc/exploratory**.

Only two unsupervised operations changed: merge nested motifs with identical entity support sets, retaining the longest one; and use `max(0, log((N+1)/(df+1)))` instead of `log((N+1)/(df+1))+1`, so observations common to all entities have zero vote. No category labels were used, no neural weights trained, and the original results remain unchanged.

| Method | Original 12 worlds | **Fresh worlds 100–111** |
|---|---:|---:|
| Original pattern MDL | 197/288 (68.40%) | 203/288 (70.49%) |
| **Redundancy-pruned pattern MDL** | **263/288 (91.32%)** | **273/288 (94.79%)** |
| Raw unigram retrieval | 271/288 (94.10%) | **273/288 (94.79%)** |
| Raw 2–3-gram | 265/288 (92.01%) | 258/288 (89.58%) |
| Shuffled raw motifs | 82/288 (28.47%) | 72/288 (25.00%) |
| Oracle feature IDs | 277/288 (96.18%) | 275/288 (95.49%) |

**Interpretation:** pruning duplicate and ubiquitous observations made the induced motif inventory considerably more useful, and the result repeated on new worlds. However, those worlds use the **same generating family and feature phrases**, not independent language. The corrected mechanism merely **matched** the basic unigram baseline in its fresh evaluation, and some rare useful patterns remain missing. This does NOT meet original E137 qualification or establish learned semantic reasoning.

## Frozen style robustness stress (worlds 200–211)

Before running style stress, its exact six sentence forms were committed in `STYLE_STRESS_PLAN.md` at commit `7fc2db8e0c372ff7fcdec63713e1302d9c3085b5`. Those forms add intervening clauses, omit articles or introduce anaphoric references while preserving underlying generated facts. The same detector settings and comparison baselines were used.

| Method | Correct /288 | Accuracy |
|---|---:|---:|
| Original pattern MDL | 152 | 52.78% |
| Pruned pattern detector | **194** | **67.36%** |
| Raw unigram | **266** | **92.36%** |
| Oracle property IDs | 278 | 96.53% |

The induced entity names remained **32/32 recovered** with no extra names in all 12 stress worlds. **But relation extraction broke when an intervening phrase separated an entity from its predicate.** This is a targeted failure in the hard-coded right-context motif extractor, not a failure to identify the names.

## What was genuinely discovered

**Established in this small controlled experiment:** repeated raw-word windows can induce stable candidate word slots, recurring n-gram representations, motif confidence and a simple provisional/consolidated distinction. Deduplicating nested patterns and suppressing ubiquitous observations materially increases downstream prediction accuracy. The detector can retain a provenance association between an entity and the exact sentence fragments that supported a match.

**Not established:** learned word segmentation, learned subject–relation–object roles across arbitrary reordering, distinguishing semantic negation, paraphrase equivalence across changed verb forms, autonomous class naming, neural weights or neuron birth, genuine understanding or continual-learning retention. Categories were supplied as *evaluation anchors*; class labels of heldout entities were not supplied. All models are statistical algorithms, not E136 neural children.

## Debug findings that determine next work

1. **Frequency != usefulness.** Frequent context such as `noted by observer` was duplicated across nested phrases and dominated scoring; rarer `has hooves` was falsely rejected.
2. **Pattern identity needs invariance.** The same relation must survive interposed wording, alternate word order, and genuine semantic paraphrase. E137 is not invariant.
3. **Retrieval has to preserve evidence provenance.** A candidate relationship should be supported by several independent observations; an unrelated co-mention must not count as membership evidence.
4. **Do not confuse anchored grouping with autonomous discovery.** Identifying 32 names and comparing their context overlap is not the same as inducing `TYPE OF` or proving a goat is an animal.

### Research recommendation: E138 (not implemented here)

Design a small, learned, **bidirectional and slot-invariant relation encoder** that proposes reusable relation structures from sentence pairs, plus a provisional evidence store. Train with self-supervised invariance across observed rewordings and counterfactual role swaps, but do not feed it generator fact IDs or hidden category labels. Evaluate on untouched templates, changed verb morphology, negation, shuffled fact assignments and unrelated co-mentions. Use unigram, TF-IDF, grammar-based slot mining, and programmed oracle as mandatory controls. Inspect each mistake before adding new examples. Keep the natural-language generation objective separate.

This is the next architectural gap, rather than another request to fine-tune E136 weights.

## Integrity

- `10/10` focused local tests passed after correcting two **mistaken test expectations**, not changing learned code. `TEST_INITIAL.log` preserves that initial test failure: the MDL miner did in fact discard `has hooves`, which is a genuine design failure and is retained here.
- `verify_repro.py` performed two clean runs with fixed Python hash seed, running the original 12-world test, exploratory old/fresh 12-world comparisons and the style stress. **All six result JSON outputs were byte-identical**; `REPRO_AUDIT.json` includes their SHA256 hashes.
- `SHA256SUMS.txt` lists packaged evidence file hashes. The GitHub PR is an open **draft**, not merged. No GitHub Actions/full-repository CI assertion.