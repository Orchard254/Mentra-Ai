# Mentra V0.25 — Hidden semantic factors: roles, voice and negation

**Status:** Completed small CPU research on 4 November 2026; all non-timing output reproduced in an independent second run. **Negative result for compositional transfer.** No checkpoint persisted or promoted; the official V0.3 student remains unchanged.

## Why we ran this

Earlier V0.17–V0.24b studies showed brittleness to punctuation, length, and token positions. An additional explanation is that a sentence contains several logically distinct properties: who acts (agent), who receives an action (patient), what happens (action), and whether the asserted event is negated (polarity). A learner can memorize surface indicators for each property without learning to combine them in new constructions.

This experiment examines four questions about each sentence: `Agent?`, `Patient?`, `Action?`, and `Negated?`. It uses short synthetic names and three English verbs (`hit`, `cut`, `hurt`) that keep their spelling in the active past and passive participle. This minimizes a verb-inflection confound but does not eliminate differences in word order, sentence length, or local word patterns.

## Pre-registered setup

- Code: `mentra/semantic_factors_v025.py`, SHA-256 `4b3727a9b851f91bf692a3d422e854c1cf13da8beb57666193ec110ca93523ea`.
- Frozen protocol: `BENCHMARK_V0.25_SEMANTIC_FACTORS_PROTOCOL.json`, internal canonical JSON SHA-256 `57d255a66635f0af10ea674cac0cc42a8553714aa286bca2ae8ccbc5b8c36714`. Both code and protocol were committed **before** optimization.
- Identical starting weights: `checkpoints/seed1012/mentra-v0.10-contrastive.pt`, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.
- Two optimization seeds: **2501, 2502**. Each arm: **160 CPU AdamW updates**, lr `0.0001`, batch size 16, clip norm 1.0. **640 total updates** across the four arms, 2 CPU threads.
- Per-arm schedule: 120 new-task minibatches and 40 exactly matched older-skill replay minibatches (prior order/old QA/copy). Both arms consume the **same multiset of 1,920 new-task QA examples per seed**; their only difference is the **batch grouping/order** of these new-task examples.
- `paired`: group active and passive versions of the same semantic events, including complementary role questions. `shuffled`: mix exactly the same new-task examples across batches.
- Training sentence forms: active positive, passive positive, active negative. **Passive negative was never trained.** The evaluation holds out entire agent–patient–verb combinations, including their reversals; all component names and verbs occur in training.
- Per form and seed, evaluate 24 held-out complete sentences: four answers must all be exactly correct for a sentence to pass. Also audit separately every role; inspect tiny historical sentinel slices, **not** full old-skill retention.
- No checkpoint selection on any evaluation family, no independent final split, no binary weights written. These are exploratory results, not release criteria.

## Held-out results — all four questions correct

| Form | Shuffled, seed 2501 | Shuffled, seed 2502 | Shuffled pooled | Paired, seed 2501 | Paired, seed 2502 | Paired pooled |
|---|---:|---:|---:|---:|---:|---:|
| Active positive | 4/24 | 3/24 | **7/48** | 2/24 | 1/24 | **3/48** |
| Passive positive | 0/24 | 4/24 | **4/48** | 2/24 | 1/24 | **3/48** |
| Active negative | 0/24 | 1/24 | **1/48** | 1/24 | 2/24 | **3/48** |
| Passive negative, **unseen combination** | 0/24 | 0/24 | **0/48** | 0/24 | 0/24 | **0/48** |

This is **not evidence that paired teaching is better**. It improved a few cases in one format but lost accuracy on another. All four runs failed completely on untrained passive negation.

### Important diagnostic: the polarity question alone

| Evaluation form | Shuffled correct | Paired correct |
|---|---:|---:|
| Active negative (`X did not hit Y`) | **45/48** | **46/48** |
| Passive positive (`Y was hit by X`) | **48/48** | **48/48** |
| Passive negative (`Y was not hit by X`) | **0/48** | **0/48** |

The model often answers `Negated?` correctly when the **training-supported pattern** contains `did not`, and treats positive passives as non-negated, but in the entirely withheld passive-negative form it **never** answers the polarity question correctly. This makes a **voice–negation composition gap** visible even before requiring all four roles to be correct.

**Crucial caveat:** `was not` is also an unseen local token sequence in the synthetic new-task curriculum. We cannot yet tell whether this failure is purely a local-word-pattern gap, a failure to combine an abstract negation feature with passive voice, or both. We must not overstate this result as proof about the model's internal representation.

## Source state and historical retention

The unmodified V0.10 source achieved **0/24 complete held-out sentences** in each evaluation form. Post-training scores were not simply artifacts of an already trained role extractor.

In-sample full-sentence scores on the 16 trained semantic events were limited too: combined across both seeds, `shuffled` achieved 17/32 active-positive, 6/32 passive-positive, 12/32 active-negative, versus `paired` at 15/32, 3/32, 9/32. The two tested methods therefore did **not fully fit** even the new training skills by step 160; underfitting is another credible contributor. We did not increase updates after observing this failure because that would tune against the exposed diagnostic.

Small older-skill sentinels showed copying unchanged at **12/12 in every run**, but previous-order `last_action` dropped from **4/8 at source** to **0/8 in three arms** and **3/8 in one arm**. The older QA action sentinel was already **0/8 at source**. These slices are not a complete retention test; they do, however, prohibit a claim that past abilities were safely retained.

## Reproducibility, resource cost and release decision

The first study took **16.865 seconds** of experiment wall time on CPU (PyTorch CPU; 2 threads). An independent re-execution from the frozen source/protocol reproduced every reported non-timing field **exactly**. Targeted V0.25 and prior V0.24b guardrails: **8/8 passing**. Machine-readable report: `benchmarks/v0.25_semantic_factors.json`.

**Decision:** Do **not** promote a model; do **not** claim reusable language semantics; do **not** create or duplicate binary checkpoint archives. The V0.25 result is negative for the tested paired-curriculum hypothesis at this CPU budget.

## Research judgment: hidden patterns inside sentences

Mentra should eventually be tested on separate, interacting factors, not assumed to learn all of them from correct next-byte answers:

1. Word identity and morphology (stem, affixes, boundaries).
2. Entity and event identity (which token sequence refers to the same thing).
3. Agent / patient / recipient roles (who did what to whom).
4. Voice and word order (active, passive, topicalization).
5. Negation and its scope (which event is denied).
6. Time, aspect, modality, and conditionals (when, whether, under which conditions).
7. Reference and discourse across sentences (pronouns, omitted roles, prior context).
8. Quantifiers, logical scope and nested clauses (`every`, `some`, `not all`).

**Next experiment gate, not executed:** separate *surface-pattern coverage* from *rule composition* with new disjoint names, controls that introduce the local token sequence `was not` in different non-target contexts, and a matched alternative that explicitly supervises intermediate agent/patient/action/polarity slots. Include a simple hand-specified parser baseline, old-skill retention, counterfactual flips, and a truly sealed independent final set. Keep optimizer budget, model parameters and training-data exposure matched; declare the protocol before any new run. A representation change is not automatically warranted from these results.
