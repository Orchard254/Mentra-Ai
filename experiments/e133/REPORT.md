# Mentra E133 — Investigate why E132 predicted PLANT or VEHICLE before altering its learning mechanism

**14 November 2026. Scientific verdict: Root failure is partly acquisition/retrieval, not only untaught analogy. Targeted lessons help known-class recall but fail robust novel-class inference. No arm qualifies. This is NOT a new official Academy student skill.**

## User hypothesis and test order
The user warned that we must not dismiss failed predictions. They asked to inspect the actual observations, diagnose *why* each failure arose, then generate further varied sentences filling those gaps, because meaningful generalization may require adequate knowledge and repeated experience. We used authentic E132 observation text, training source, results, and all 3 saved seed checkpoints—not reconstructed prose from an earlier assistant answer.

The root E132 model uses known alphabet and fixed space-separated word IDs, **not emergent neuron creation**. All 63 distinct words from 585 observations were automatically registered by a recurrence >=3 counter. E132 had no autonomously growing concepts or learned cross-sentence relational memory.

## What E132 was actually shown
- 585 sentence instances, 531 unique, across 7 property sentence templates.
- **Cow, sheep, horse**: each 42 property sentences plus **9 labeled class sentences** (3 different category templates repeated 3 times). **Goat**: 42 property sentences, **0** class sentences.
- **Truck, bus, car**: 42 property + 9 class each; **tractor**: 42 property, **0** class.
- **Rose, lily, fern**: 42 property + 9 class each; **cactus**: 42 property, **0** class.
- Goat and cow share six exactly matching generated properties: *eats grass*, *drinks water*, *walks outside*, *rests near trees*, *needs food*, *sleeps quietly*. Truck/tractor and rose/cactus likewise share their own six property patterns.
- Labels **animal, vehicle, plant** each occur in 27 old observation sentences, 81/585 labeled sentences overall; only 27 distinct category statements are repeated 3×. Most randomly masked word targets are NOT category labels.

**Information sufficiency judgment:** A simple pre-programmed property-overlap algorithm can hypothesize all 3 withheld class labels from these observations (as E132's own baseline did, 3/3). Thus source evidence for these particular synthetic analogy tasks was present. However identical behavior is not a logical proof of common category; real-world category evidence needs independent validation. Also E132's neural design was never forced to gather properties from multiple observed sentences.

## Original model failure traced into real saved checkpoints
**In a controlled 18 labeled-exemplar slice**, seed1301 recovered only 3/18 old class labels, seed1302 4/18, seed1303 16/18. **Across all 27 labeled-exemplar prompts/seed**, original count was 9/27, 9/27, 21/27. So in two seeds, a preceding acquisition or retrieval failure makes an analogy test premature.

**Subject-swapping diagnostic:** On the exact prompt `the [entity] is a type of [MASK]`, seed1302's predicted category distribution is almost identical for *cow* and *truck*:
- Cow: P(animal)=0.12782, P(vehicle)=0.45528, P(plant)=0.38975.
- Truck: P(animal)=0.12772, P(vehicle)=0.45507, P(plant)=0.39022.
- Sum of absolute differences across these three categories is ~0.0008. (Tiny class identity effect.)

**Attention diagnostic:** seed1301's failure on `the goat is a type of [MASK]` attends ~0.517 to `is`, ~0.220 to `of`, ~0.106 to `type`, and ~0.050 to `goat`. The architectural attention query is computed from **masked token identity + absolute position**, and the network compresses whole sentence to one weighted vector. It has no explicit *retrieve property memories for this entity, compare with known categories* operation. Attention patterns are descriptive, not causal proof that these specific words caused the error.

**Static lexicon limitation:** both unseen strings `giraffe` and `unicorn` map to the same `<unk>` word ID; there is no new temporary neuron or ability to represent them separately.

## Experiment arms, precommitted BEFORE training
The primary E133 `PROTOCOL.md` was committed to GitHub as `16659ca4c5fb4612162ae08592cb9797bf41fa98`. Starting from each of the **exact original E132 seed1301/1302/1303 neural weight files**, we trained only temporary copies. Original parent binaries were verified unchanged by SHA256.

Both arms used exactly **180 optimizer updates**, AdamW lr 0.0008, batch 64 = 32 category masks and 32 property masks per step (5,760 of each target), no category label supplied for heldout goat/tractor/cactus, vocabulary frozen.
- **A — Focused repetition:** original E132 81 category-bearing exemplar sentences and 504 property sentences, but category mask specifically trained 50% of each step.
- **B — Varied relationship observations:** 108 NEW passages combining familiar exemplar property observations and their already known class, and 216 NEW property-only sentences for all entities including goat/tractor/cactus. Examples: `The cow eats grass. The cow is a type of animal.`; `The classification for the cow is animal. Today the cow drinks water.`; `Outside the goat often drinks water.`; `Today at home the tractor uses fuel.` No heldout class labels. No exact entire E132 test sentence appears.

The test questions were held fixed from E132: 27 previously labeled category prompts ×3 seeds, 9 never-labeled analogy prompts ×3 seeds (only 3 independent entity-category facts), 216 changed sentence-template fact prompts ×3 seeds, plus 100 original masked observations ×3 seeds as a familiar-pattern regression check.

### Primary, preregistered A/B results

| Metric | E132 parent | A focused repetition | B varied observations |
|---|---:|---:|---:|
| Known exemplar category prompts (/81) | **39** | **75** | 55 |
| Untaught category analogies (/27) | 9 | **14** | 10 |
| Different-structure fact completions (/648) | 90 | 156 | **214** |
| Masked original-observation reconstruction (/300) | **242** | 217 | 189 |

**Interpretation:** Increasing attention to labels during training substantially increases recall of categories that were already demonstrated: 39→75/81. This confirms that initial E132's learned old category knowledge was deficient, not merely analogical ability. Yet untaught category transfers remain 14/27 and 10/27; neither reaches preregistered 6/9 per seed or 80%/seed familiar fact gates. Varied sentences improve structural completion from 90→214/648 but are still much worse than E132's nonneural TF-IDF observed-text retrieval **543/648** (not rerun/tuned here). Familiar reconstruction degrades with both A and B. New learning visibly interferes with other reconstruction behavior.

**Severe wrong confidence:** After A, seed1301 predicts `vehicle` for `the goat is a type of ____` at **94.14%** posterior probability, despite goat having six matching properties with cow/sheep/horse in the source data. A higher softmax score is not evidence of verified conceptual understanding.

### Post-hoc diagnostic C — explicitly teach the previously withheld facts
This is **NOT** part of preregistered A/B and was committed as a separate addendum before training C (`0c75e0bbf5223f5c4dfaf804ac8d0ce537023e8c`). It adds 36 class-bearing passages for goat, tractor, cactus, e.g.
- `The goat eats grass. A goat is a type of animal.`
- `The classification for a tractor is vehicle. Today the tractor uses fuel.`
- `The cactus needs sunlight. A cactus is a type of plant.`

C has the same 180 optimizer updates, mask budget and original checkpoint initialization as A/B, but **additional direct teacher information**. The original three category templates remain whole-sentence unseen, not explicitly omitted class targets. C tests **recall and near-phrase transfer of directly taught facts**, never discovery of an untaught category.

| C result | Known class questions /27 | Now-taught category questions /9 | Fact completions /216 | Familiar masked examples /100 |
|---|---:|---:|---:|---:|
| Seed1301 | 9 | **3** | 78 | 63 |
| Seed1302 | 21 | **7** | 50 | 67 |
| Seed1303 | 27 | **9** | 76 | 62 |

Even giving it **the true missing labels** failed for seed1301, which defaulted to `animal` across all three held entities. Two other seeds responded more. The model is inconsistent in using entity-conditioned knowledge even when it has been directly taught in another sentence frame.

## Candidate causes, evidence vs unresolved uncertainty
1. **Insufficient category-target training in E132:** strongly supported by A known-class improvement (39→75/81). E132 used random token masking and trained many filler words. This is one component, but not complete explanation.
2. **Failure to retrieve evidence specific to the subject:** strongly supported descriptively by subject-swap probability invariance and low entity attention in some seeds. The architecture lacks explicit multi-sentence relational retrieval. The precise causal role of attention vs decoder is unproved.
3. **Inadequate pattern variety:** B boosts new-format fact prompts but not class inference; variety *alone* is insufficient for this architecture. We did not hold every aspect of information distribution identical beyond updates/mask counts; B includes new content and contexts.
4. **Ambiguous/incomplete category evidence:** the task's ontology is defined by a synthetic generator. A property-overlap method can infer the intended label, but similarity cannot establish truth for arbitrary entities in natural language. The withheld task should have allowed a provisional hypothesis, not asserted certainty.
5. **No creation/consolidation of neurons:** E132 word IDs were preassigned after frequency counts, and E133 only copied and updated existing neural parameters; never allocated new units. E132/E133 cannot test the user's proposed true provisional working memory architecture.

## What to test next, not assume
Before another large-model or category benchmark, prove a small pipeline:
- Individually identify words and repeated property observations in a provisional memory.
- Given `goat`, retrieve the **six recorded evidence patterns** and the **labeled exemplars** supported by observed sentences. Make the evidence paths inspectable.
- Rank candidate labels with uncertainty and explicit `unknown/ask-for-evidence`, not just forced argmax. Keep unverified analogy separate from learned truth.
- Train an evidence **selection** module (not a handwritten animal dictionary), with it compared to a simple Jaccard retrieval baseline, and evaluate on **new entity/category families and independent sentence templates**.
- Confirm older associations are unchanged until a separately measured consolidation gate passes. Make temporary memory and new neuron allocation measurable rather than metaphorical.

## Reproducibility
Scripts `e133_debug_retrain.py`, `e133_direct_label_control.py` and their precise parent E132 saved binaries/source are bundled in the downloadable ZIP, as are `VARIED_SENTENCES.txt` and `DIRECT_LABEL_SENTENCES.txt`. `EXPOSURE_AUDIT.json`, per-seed predictions `RESULTS.json`, `DIRECT_LABEL_CONTROL.json`, `DEBUG_BASELINE.json`, `SUMMARY.json`, and source/test transcripts preserve all successes and failures.

- **10/10 focused local tests pass** for corpus counts, true answer withholding in A/B, corpus no-leak checks, parent identity, unknown-token behavior, and C diagnosis.
- From a fresh extracted copy of all three E132 parents, **all 9 child checkpoint binaries (3 seeds × A/B/C) reproduced byte-for-byte**, plus main result JSONs; original parent checkpoint binaries unchanged. See `VERIFY_REPRO.log`.
- No full repository CI/GitHub Actions verified. Not part of qualified Academy F1 lineage. This is a very small synthetic study with only 3 category facts held out, no independently authored challenge generator, and no ability to conclude biological-like understanding or general causal reasoning.

**Scientific verdict: useful diagnosis; no E133 arm qualified. Do not merge.**