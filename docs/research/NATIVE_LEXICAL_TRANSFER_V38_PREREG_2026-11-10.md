# Mentra V38 — native neural vocabulary/syntax transfer (preregistered)

**Date: 2026-11-10.** Existing draft PR #26 only; no merge; frozen Foundation and prior verdicts unchanged. **No fresh seeds may run until the exact experiment source, these gates, development evidence and focused tests are committed and remotely verified.**

## Research question

Can Mentra's native 1-layer, 2-head, 24-dimensional `MentraLM` reuse a learned representation when **10 new token identities** (eight noun IDs 32–39, two voice marker IDs 40–41) and a changed word order are introduced, while retaining its previous skill **without old-example rehearsal**? Compare against independently initialized scratch and unrestricted shared-model fine-tuning. The task is a human-designed 5-position pointer classifier, not unconstrained language generation. Synthetic actor/patient labels and grammar are fully engineered and provided externally.

Old sentence: `[BOS, voice, noun1, verb, noun2, polarity, tense, question]`; new sentence: `[BOS, verb, new_noun1, new_voice, new_noun2, polarity, tense, question]`. AGENT answer is pointer slot 0 if active, slot 2 if passive in either grammar. The old model has a 32-token tied embedding/head; expansion creates a 42-token model, copying old rows and all native trunk weights, with new embeddings initialized independently. Source task pretraining is charged as 240 AdamW steps×32 current-old labels, using 256 unique train, 96 validation and 128 held-out old instances. For all experiments, ordered actor/patient pairs are disjoint across train/validation/test within each grammar. Each new-task learner receives 256 unique training and 96 validation new-syntax examples, 128 held-out examples, 240 AdamW steps×32 new-label presentations; no old labels appear in second-phase gradients.

Four prespecified arms, matched within each seed:
1. `frozen_new_rows`: copy pretrained native source and frozen old 624-weight route; train only the 10 new 24-d embedding rows and a new 624-weight route; all old embedding rows and native trunk weights are frozen. This has **864 effective updated slots** (240 new row values +624 route values), though the optimizer sees a full 42×24 embedding parameter tensor with 32 old rows gradient-masked.
2. `plastic_no_replay`: same pretrained source and newly initialized rows/route, train all native weights and new route on *only* new examples; old route frozen; measure old-task forgetting.
3. `scratch`: independent 42-vocab native model trained on the new task with the same new-token embedding initialization, new route initialization, 256 train examples and 240-step optimizer budget. Its old task is **not** available and old retention is N/A.
4. `zero_shot`: expand pretrained source but use the unchanged old route with **zero new optimizer steps**. It is a diagnostic, not a useful learner.

The source embeddings, grammar, teacher, externally provided task ID, pointer output representation, known word order and new vocabulary allocation are all researcher designed; thus any positive result demonstrates **bounded native-model adaptation, not autonomous meaning discovery**.

## Locked seeds and measurements

Development seeds **58101, 58102, 58103**. Fresh seeds **58201–58205**, no replacement. All arms share their seed's source model, old/new pair partitions and identical current-new training example stream; route/tag-based init is fixed. Each old source learns for 240 steps. Each trained new arm learns for 240 steps regardless of mastery; first two consecutive >=95%-validation checkpoints are recorded every 20 steps (not used for early stopping). No tuning after fresh inspection.

For each seed/arm report: old source heldout /128, new train/validation/heldout /256,96,128, first mastery step (or censored >240), retained old test before/after, parameter and old embedding/route digests, trainable parameter count and effective new-row count, new optimizer steps, unique new labels, new gradient presentations, old source pretraining costs, process CPU time, and no-replay truth. Aggregate across five seeds; don't treat 640 heldouts as 640 independent runs. Preserve complete raw JSON and SHA256 evidence.

## Prospectively fixed pass/fail gates

1. **Integrity:** 11 focused tests pass locally; experiment and tests' committed Git blobs match locally executed bytes before fresh; 5/5 fresh seeds with four arms each and no source/hyperparameter edits or replacement. Stop if integrity fails. Entire original-repo CI is separately reported, never implied.
2. **Old-source qualification:** all five source models reach >=95% of 128 old heldout after 240 steps. Failure prevents transfer claims.
3. **Frozen retention:** zero old-test correct-answer decrease for every seed; old route and first 32 embedding rows byte-identical, and no old example gradients in new training. Any failure = retention FAIL.
4. **New-task bounded acquisition:** frozen arm reaches >=95% pooled new heldout and >=95% on each individual seed. This is not general language meaning.
5. **Scratch comparison:** frozen pooled new-task accuracy within 10/640 of scratch; if worse by >10 = noninferiority FAIL. Report pairwise mastery steps (with >240 right-censoring) and **do not** claim marginal acquisition efficiency unless measured steps to mastery are lower in >=4/5 seeds and their median improves. Same fixed 240-step training budget per arm means actual optimizer cost is not reduced here.
6. **Plastic retention diagnostic:** count old correct answers lost; a zero or positive change does not invalidate V38, but no forgetting-prevention advantage can be claimed without observed degradation.
7. **Zero-shot diagnostic:** report without interpreting unfamiliar token outputs as genuine zero-shot semantics.
8. **Full resource accounting:** source pretraining = 240×32 presentations per seed for transfer; new training = 240×32 per trained arm; scratch only pays new training. Include expanded model+route capacity and new-row optimizer slots. Report cumulative and marginal resource costs separately.
9. **Scientific honesty:** no claim of real unseen-language understanding, discovered representations, autonomous new skills, model-size independence, irreversible forgetting, or a general breakthrough. PR remains draft/unmerged.

## Pre-fresh development check (not prospective evidence)

At 240+240 optimizer steps on three development seeds, frozen new-task heldout **380/384** and zero old-test loss, plastic **384/384** with **179/384** old correct answers lost, scratch **384/384**, zero-shot **185/384**. Frozen first-mastery checkpoints were 120,40,40 steps versus scratch 60,60,60; no clear general efficiency advantage. A focused unit-test assertion about *exactly balanced* training labels failed because the fixed random per-pair selection is approximately balanced; the assertion was corrected to validate both labels are represented and all labels accounted for. **11/11 tests then passed.** This test repair occurred before fresh. The raw developmental JSON and logs are evidence, not fresh-seed success.

This V38 direction deliberately moves beyond V37's proxy contract but remains a constrained synthetic pointer task, and it will not merge into Foundation by itself.
