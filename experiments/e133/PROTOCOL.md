# E133 — failure-first investigation of E132 category errors (PRE-TRAINING PROTOCOL)

Date: 2026-11-14. Stacked on E132 draft research branch; independent of accepted Academy F1. The user requested investigation before attempting to "correct" failed predictions.

## Confirmed pretraining diagnostics (original immutable E132 checkpoints)
- Reopened real E132 source and seed1301/1302/1303 saved PyTorch weights, verified lexical categories and observation generator.
- Category recognition for a controlled 18 previously LABLED exemplar/known-category templates: seed1301 = 3/18, seed1302 = 4/18, seed1303 = 16/18. Thus two seeds fail to retrieve explicitly taught categories; this is not solely untaught goat analogy failure.
- In seed1302, changing 'cow' to 'tractor' barely changes category probabilities in 'the [entity] is a type of [MASK]'; labels mostly follow sentence-frame prior, not entity.
- Code path: masked-position attention query derived from mask token embedding + absolute positional embedding, not an entity-conditioned query; single attention head. Category sentences are 81 of 585, only 27 unique category phrases repeated; random masking spends most updates on common words.
- Dataset includes all six shared category-specific properties for both heldout and exemplar entities. This is enough for similarity-based hypothesis, but not logically guaranteed class membership. A programmed property-overlap control recovers goat/tractor/cactus; not neural proof.
- Original test prompts and results are retained, NOT tuned or erased.

## Controls / arms
Start each arm from *same saved E132 checkpoint* for seed1301,1302,1303. Original parent is never overwritten.
- PARENT frozen E132.
- A (focused repetition): further learn from the exact ORIGINAL observed category sentences (known exemplars only), interleaved 1:1 with original observed property examples. Mask category word on category examples and final object word in property examples.
- B (varied relational bridges): same optimizer/label-example budget, but category examples are novel grammatical TWO-sentence passages containing a known entity's observed property AND its already taught category; property examples are new grammatical rearrangements for ALL entities including heldout goat/tractor/cactus. No category labels or co-labeled property/category passages with goat, tractor or cactus.
- Original vocabulary fixed, all new sentences use only words registered in E132, and none of the full original 216 fact or 9 heldout category TEST sentences may equal a training sentence.
- Both arms: 180 AdamW steps, learning rate 0.0008, weight decay 0.001, 64 items/step, 32 category-target + 32 property-target; exact count and steps match. Loss is normal categorical cross entropy, no special relation labels beyond masking observed tokens. All weights in *temporary copies* are trained; original parent checkpoints immutable.
- Use same per-seed stochastic schedules for both arms. No heldout labels (goat=animal, tractor=vehicle, cactus=plant) occur in training for A or B.
- Targets: known labeled category prompts (9 exemplar entities ×3 templates =27 per seed), unseen heldout category analogy (3 entities ×3 prompts =9/seed), 216 original heldout fact prompts/seed, and a subject-sensitivity counterfactual (how predictions vary when swapping entity while keeping template fixed).
- Use E132 learned model as-is; no architecture change in E133. Baseline TF-IDF from E132 included for original fact eval.
- Retention: sample 100 masked observations from original data (RNG independent of training) to measure old knowledge loss; conclusions about retained identity are limited.
- Scientific pass requires category prompts for previously labeled exemplars >=24/27, heldout categories >=6/9 per seed, original fact >=50% for each seed, and no degradation >5pp on old observations. Mere improved training fit is not generalization.
- A vs B must be reported regardless of failures. If no benefit, document as negative evidence and investigate architecture/representation binding next. Post-hoc additional arms are explicitly exploratory.

Limits: previous E132 stimuli are synthetic and hypothesis-derived; new generated examples remain within these same word/property families. No independent real-world language test, no dynamic neuron creation, no official Mentra Academy skill added; GitHub CI unverified owing known credits issue. DRAFT / DO NOT MERGE.