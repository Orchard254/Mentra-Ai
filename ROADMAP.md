# Mentra incremental roadmap

## V0.1 — Foundation (completed)

- [x] Original initialized decoder-only Transformer.
- [x] Byte-level tokenizer, training, local generation and saved weights.
- [x] Smoke tests.

## V0.2 — Controlled language generation (demonstrated)

- [x] Deterministic sentence generator with separate train/validation/test sentences.
- [x] Dataset manifest, validation-selected checkpoint, held-out test.
- [x] Recognizable short English sentences under a restricted grammar.
- [ ] Larger, appropriately licensed natural-language corpus and fluency evaluation.

## V0.3 — Bounded Teacher–Student learning (demonstrated)

- [x] Teacher planning protocol and local deterministic diagnostic teacher.
- [x] Optional OpenAI-chat-completions-compatible remote planning interface (unit-tested; **not live-tested**).
- [x] Two question-answering skills with disjoint source-sentence splits.
- [x] Answer-only supervised training, targeted lessons, QA rehearsal, language rehearsal.
- [x] Validation-based decision to continue, advance, or reject a regressing candidate.
- [x] Independent held-out test after checkpoint selection.
- [ ] Live larger-LLM teaching with approved provider, budget and license.

## V0.4 — Scientific comparison (next)

- [ ] Compare adaptive teacher against fixed balanced teacher using identical training data, model and optimizer budget.
- [ ] Evaluate unfamiliar sentence structures, not just unseen combinations of the same template.
- [ ] Track final language retention and task forgetting with frozen tests.
- [ ] Expand teaching/examination only after narrow results hold up.

## Graduation rule

A capability is provisional until supported by tests on unfamiliar examples. Never hide regressions: save prior weights and compare new versions before promotion. Keep budgets small and results reproducible.

## V0.4a — Teacher-authored paraphrase probe (completed; not promoted)

- [x] Diagnose a weakness in V0.3 question paraphrases.
- [x] Author small targeted teaching examples with prior-skill rehearsal.
- [x] Code a deterministic local training experiment with validation-based checkpoint gates.
- [x] Run an independent final test on untrained question wordings.
- [x] Record **negative** transfer outcome; retain official V0.3 checkpoint.
- [ ] Design truly diverse wording families and test on new unseen ones.
- [ ] Compare adaptive teaching with fixed training at equal token/compute budget.

## V0.4b — Fixed vs adaptive curriculum comparison (completed, not promoted)

- [x] Use identical original V0.3 initialization, seed, steps, batch size and optimizer for both arms.
- [x] Partition training, validation and final-test *question wordings* as well as source sentences.
- [x] Record eligible denominators under the model's 64-byte context limit.
- [x] Establish gains versus unmodified V0.3 on a narrow prompt-transfer test.
- [x] Document that adaptive barely exceeds fixed teaching (14/45 vs 13/45); no superiority claim.
- [ ] Improve transfer to new action-query wording; test more independent syntax.
- [ ] Repeat trials on multiple training and data seeds without tuning against the final test set.

## V0.5 — constrained copying prerequisite (experimental; no overall model promotion)

- [x] Train a controlled copy primitive on disjoint 2–4-character strings from a shared nine-character alphabet.
- [x] Preserve old QA and basic language validation with explicit regression gates.
- [x] Achieve 89/90 exact matches on a previously untouched copying test set.
- [x] Confirm through a post-hoc audit that copying alone does **not** fix novel actor/action extraction.
- [ ] Teach supervised **span extraction** from short sentences while testing unseen content and new sentence structures.
- [ ] Expand alphabet/length distribution, add several random seeds and independent frozen test sets.
- [ ] Compare against matched-compute baseline and preserve the official V0.3 model until robust transfer is demonstrated.

## V0.6 — First unseen-span extraction experiment (research only)

- [x] Train on synthetic sentences with words excluded from previous copy training.
- [x] Improve exact match on withheld new actor/action strings from 0/90 to 48/90.
- [x] Track legacy QA, copying and language loss; save a separate research checkpoint.
- [x] Run post-hoc syntax-shift stress tests; record failure to transfer to changed structures.
- [ ] Develop variable sentence structures using a fresh untouched test set before promotion.
- [ ] Compare against matched-compute alternatives with multiple seeds.

## V0.7 — Unseen sentence-structure transfer (completed; not promoted)

- [x] Separate new training, validation, and final-test syntax, plus disjoint actor/action words.
- [x] Train from V0.6 research weights while protecting old QA, copying and language performance.
- [x] Run final withheld structural transfer evaluation once after selecting the checkpoint.
- [x] Diagnose sharp gap between lexical transfer on trained syntax (277/384) and novel syntax (2/192 validation).
- [x] Preserve V0.7 checkpoint as research-only and keep official V0.3 unchanged.
- [ ] V0.8: examine compositional syntax training versus held-out combinations, with new independent test sets.
- [ ] Assess context-window limitations and multiple-seed stability.

## V0.8 — Recombining familiar components (research milestone; not promoted)

- [x] Design independent whole-combination splits for prefixes, role frames and suffixes; guarantee every atomic component appears in training.
- [x] Exclude prior V0.5–V0.7 lexemes and previously exposed full templates from held-out evaluation.
- [x] Compare four-template control with 26-template component-diverse training at matched optimization-step budgets.
- [x] Run corrected two-seed CPU experiments (808 and 809), with honest denominators and regression gates.
- [x] Verify combined retained QA at 24/24 and copying at 89/90 in both selected component-diverse checkpoints.
- [x] Preserve V0.3 as official and V0.8 research weights separately; publish limitations and 57 passing local tests.
- [ ] V0.9: investigate genuinely novel structural *components*, rather than combinations of already-seen ones.
- [ ] Test more independent seeds, longer contexts and a larger output alphabet before broader capability claims.

## V0.9 — Two-event conditional selection (completed research; no promotion)

- [x] Add an independent test of a new first/last selection operation requiring four distinct answers per sentence.
- [x] Use two-event order swaps, disjoint vocabularies, and independent withheld surface formats.
- [x] Compare one fixed format vs three varied formats with equal training updates and retention gates.
- [x] Detect forgetting in an exploratory pilot, add V0.8 **training-only** grammar rehearsal, run two corrected seeds.
- [x] Measure both individual question accuracy and the stricter all-four-correct metric; **only 1/192 complete sentences passed**.
- [x] Preserve stable V0.3 and research checkpoints separately; document negative result.
- [ ] Next controlled experiment: contrastive order-swapped teaching, balanced weak-skill allocation, and all-four-correct checkpoint criterion, evaluated on fresh untouched data.
- [ ] Test distinct alphabets/longer inputs and compare against a simple positional rule baseline before interpreting any gains as reasoning.

## V0.10 — Paired first/last contrastive curriculum (research only)

- [x] Test complete *four-answer* sentence correctness, including reversed event-order counterfactuals.
- [x] Match optimizer updates/batch sizes and use identical training example pools for ordinary versus contrastive batches.
- [x] Reject an over-aggressive exploratory protocol and restart with previously unexposed lexical splits.
- [x] Replicate corrected comparison on two independent seeds: 37/192 contrastive versus 30/192 ordinary complete sentences.
- [x] Preserve earlier QA, copying, grammar and previous order-skill checkpoints through validation gates.
- [x] Record the serious flaw: both contrastive validation checkpoints scored zero complete sentences (one ordinary checkpoint reached 1/96), forcing secondary-metric selection for the contrastive models.
- [ ] V0.11: independently investigate structural-validation difficulty and robust complete-sentence checkpoint selection on new splits.
- [ ] Verify multi-seed generalization beyond restricted synthetic grammar before model promotion or increasing size.

## V0.11b — Frozen novel-format audit (complete)

- [x] Freeze new structural families, lexical exclusions and whole-sentence scoring **before** inference.
- [x] Evaluate four existing research checkpoints on a one-time, balanced, counterfactually reversed independent benchmark.
- [x] Diagnose residual validation easy-format concentration and zero complete-sentence success on fresh finals.
- [x] Preserve weights and official V0.3; no new full-history archive.
- [ ] V0.12: design new preregistered data and family-based lesson selection, then compare matched baselines on untouched final sets.

## V0.12 — Matched-content structural diversity (completed research; not promoted)

- [x] Freeze new five-letter actor/action lexicons and four balanced validation/final format families before any experiment.
- [x] Compare one restricted versus eight diverse training formats with matched semantic pairs, order swaps and equal CPU update budgets.
- [x] Run pilot without final test and independently seeded corrected experiments (1212/1213), with prior QA, grammar, order, copy and language retention gates.
- [x] Record **5/128 versus 0/128** complete final sentences for diverse vs restricted in seed 1212, and **0/128 for both** in seed 1213; reject training gains that fail retention.
- [x] Preserve V0.3 as official and new research weights as a small incremental recovery artifact.
- [ ] Next: investigate stability/plasticity and role-focused retention rather than scaling the same brittle curriculum or reusing exposed benchmarks.

## V0.13 — Rehearsal role starvation and strict retention (completed diagnostic; no promotion)

- [x] Reconstruct V0.10/V0.12 old-skill replay coverage and identify a deterministic index bug.
- [x] Provide a balanced replay scheduler while preserving exact legacy reproducibility.
- [x] Preregister and run a same-budget, two-seed diagnostic on previously exposed validation; both balanced arms retain old QA `Who?` at 100%, while legacy falls to 75%.
- [x] Detect a second gate weakness: aggregate old-order retention can conceal 27–29 percentage-point losses in first-actor accuracy.
- [x] Add a per-role regression audit; no checkpoint or GPU promotion.
- [ ] V0.14: strictly independent fresh training/validation/final split, balanced replay, **per-skill** old-order gates, matched compute and an untouched final test.

## V0.14 — Strict per-role retention pilot (research closed; failed go/no-go gate)

- [x] Freeze previously unseen five-letter lexemes and new structural families before training.
- [x] Compare equal-budget balanced replay against first-actor-tilted replay, controlling all new training examples.
- [x] Add opt-in per-role checkpoint retention gate while retaining historical V0.12 defaults.
- [x] End pilot without accessing the independent final split if neither arm retains earlier skills.
- [x] Document rejected candidates and full diagnostic evidence; do not promote or save new weights.
- [ ] Next: investigate **grammar-action gradient interference** with low-cost paired training-only probes before selecting a new curriculum.
- [ ] Freeze an entirely new independent test only after a viable retention strategy has been justified. Do not use already-exposed V0.14 validation for a new promotion claim.

## V0.15 — Training-only gradient interference investigation (completed, diagnostic)

- [x] Measure task-gradient dot/cosine across two preserved checkpoints and eight older skills, with no test access.
- [x] Preserve the first oversized-step measurement and label the linearity failure.
- [x] Freeze a separate **post-hoc** gradient-normalized calibration, measure paired fit versus disjoint training probes.
- [x] Verify source model hashes unchanged; collect **126 passing tests in five groups**.
- [x] Keep V0.3 stable, no research model promoted and no duplicate binary archive.
- [ ] V0.16: pre-register a minimal, matched-update/gradient-norm control with strict per-role retention and fresh structural validation; allow a pilot early-stop before final test.
- [ ] Do not infer that negative dot products by themselves prove causal forgetting or justify gradient surgery.

## V0.16 — Minibatch timing and gradient clipping (diagnostic, complete)

- [x] Freeze a matched-minibatch experimental protocol before the pilot.
- [x] Compare blocked vs spaced rehearsal with the **identical set of training batches**.
- [x] Compare clip 1.0 vs 0.25 with identical spaced batch order and AdamW updates.
- [x] Preserve individual-role, copy and language retention checks.
- [x] Stop after three 40-update pilot arms scored 0/72 all-four validation sentences; no new weights.
- [x] V0.17: minimal overfitting/learnability sanity check (four-answer discrimination before more optimization).

## After V0.17 — calibrated growth instead of more optimizer complexity

The CPU in-sample overfit sanity test passed (**4/4 complete tiny training sentences after 20 updates, confirmed at 40**). Next freeze a fresh recombination and format-transfer probe before reading any answers; compare independently held-out examples and regression metrics as the student scales beyond memorization. No promotion until that evidence and old-skill retention are both convincing. Keep source code/reports in GitHub and preserve existing Library checkpoint lineage without duplicating ZIPs for diagnostics.

## After V0.18 — Verified tiny recombination; format transfer still open

- [x] Freeze a one-time evaluation comparing **new combinations** versus **new surface formats** with the same known actor/action words.
- [x] Verify 7/8 fully correct familiar-format cross-pair sentences after tiny supervised fit, versus 0/8 in the source model.
- [x] Record 0/8 and 0/16 fully correct sentences when formats change; don't claim generalized language ability.
- [ ] Design a distinct, frozen **format-transfer** experiment with a matched single-format control and unseen validation/test templates; do not reuse V0.18 exposed templates for checkpoint selection.
- [ ] Replicate across source seeds and add strict old-skill retention before promoting any model beyond V0.3.

## After V0.19: prevent forgetting before more structural transfer experiments

- [x] V0.19 precommit and run equal-semantic fixed-versus-varied format teaching on two CPU RNG seeds.
- [x] Preserve one-time final-test isolation when no retention-safe validation gain appears.
- [x] Document zero qualifying checkpoints and old grammar/order regression; preserve V0.3 stable release and Library weights.
- [ ] Diagnose which **training-only rehearsal proportions and learning rates** protect individual old QA, grammar and order roles without a measurable loss in new-task validation progress.
- [ ] Require repeatable retained-skill gains and balanced four-role correctness across validation families **before** investing in more independent structural final tests, higher model capacity or GPUs.

## After V0.20 — validate the learning-rate discovery without leaking tests

- V0.20 completed: a lower learning rate (0.00010) improved tiny in-sample learning and preserved historical retention across two optimizer seeds. This **does not** establish generalization.
- Freeze genuinely new structural validation/final examples and distinct semantic recombinations **before** using the reduced-rate policy to select any candidate checkpoint.
- Keep old-role individual regressions, copying and language-loss gates. Test the fixed learning-rate hypothesis at a bounded equal-update budget; refrain from sweeping settings on exposed V0.19 data.
- Save and publish model weights only if independent structural transfer and earlier-skill retention both improve reproducibly. Official V0.3 unchanged.

## After V0.21 — understand the format-transfer boundary before scaling

- [x] Freeze unseen validation/final format combinations and fresh known-word pair splits before training.
- [x] Compare the old and reduced learning rates at equal minibatches and two seeds with role-specific retention.
- [x] Observe **8/8** correct in one unseen composed format but **0/8** in another, even at retention-safe checkpoints.
- [x] Apply the preregistered **each-format** readiness gate; no checkpoint selected, V0.21 final remains sealed, and official V0.3 remains unchanged.
- [ ] Diagnose which delimiter and label interactions are missing using **training-only ablations**, without tuning on the exposed V0.21 validation templates.
- [ ] Design genuinely new structural families and new source initializations for independent replication before adding training compute or publishing upgraded weights.

## After V0.22: prioritize taught-format reliability before more novel syntax

- [x] Isolate label, pair-separator and event-joiner formatting factors in training-semantics-only probes.
- [x] Diagnose the previously taught slash-joined format as disproportionately unlearned (0/4 and 1/4 all-four-correct in two seeds).
- [x] Preserve first diagnostic scorer failure plus separately frozen fixed protocol before any optimizer update.
- [ ] Next research: train-only equal-token, matched semantic supervision for `:` and `/` **without adding new format families**, verify exact four-role learning and prior-skill retention across seeds.
- [ ] Prospectively freeze *new* structural validation/final families only after a reliable taught-format gain; do not recycle V0.21 or V0.22 exposed probes.
- [ ] Official V0.3 unchanged; no checkpoint promotion or GPU scale absent independent cross-format replication.

## After V0.24b — Stop syntax-augmentation loops; examine representation

- [x] Independently reproduce V0.23 run from archived V0.10 weights, with exact per-role/retention metrics.
- [x] Freeze corrected V0.24b protocol before training, compare matched-length symbol-diverse prefixes at identical source/updates across three seeds, and independently reproduce all measured fields.
- [x] Report narrow gains (notably +5 spaces 7/12 vs 2/12), base-format loss (10/12 vs 12/12), and single-seed concentration of unseen-symbol gains. Maintain official V0.3 release, with no weights saved.
- [ ] Next gate: formulate a **matched-parameter, matched-compute** absolute-position versus alternative-position-representation study using independent source initializations and new lexical/structural families. Freeze the new data families, four-role gate, complete older-skill retention, and CPU budget **before** looking at independent results.
- [ ] Do not infer that positional embeddings are the causal mechanism from prefix probes alone; do not add larger models, more formatting variants, or tools without evidence of transferable role learning and retention.

## After V0.25 — Isolate compositional meaning from local surface phrases

- [x] Freeze V0.25 counterfactual actor/patient/action/polarity protocol and source code before training.
- [x] At identical sample exposure and CPU budget, compare grouped paired active/passive lessons to shuffled lessons across two optimizer seeds.
- [x] Preserve the negative result: 0/48 correct **polarity answers** on unseen passive-negative forms in *both* arms; replicate all non-timing results, with no model promotion.
- [x] Record an additional limitation: poor mastery of several training forms and regression of an older order-role sentinel despite copying staying stable.
- [ ] Next **single low-cost gate**: distinguish a novel local `was not` sequence from a missing abstract voice × negation composition. Design heldout structural controls and training-only bridge evidence, matched data/steps, multi-seed initializations, and fully auditable retention. Freeze protocol before any model run.
- [ ] Consider explicit intermediate semantic-slot supervision only as a controlled alternative to direct QA, **not** as an assumed architectural improvement. Compare against trivial rule-based parser baseline and negative controls; avoid adding tools or model size without evidence.

## After V0.26 — Target role binding rather than adding more phrase variants

- [x] Freeze a matched auxiliary phrase-control protocol **before** training, using the same starting checkpoint, base task batches, replay steps, learning rate, and CPU budget.
- [x] Reproduce on two optimizer seeds: exposure to `was not` without the complete target construction improved passive-negative polarity to **46/48** (versus **0/48** did-not control).
- [x] Preserve important tradeoffs: complete four-answer performance only **1/48**; positive-passive polarity dropped from **48/48** to **33/48**; historical `last_action` fell from **4/8** at source to **0/8** in every arm.
- [x] Independently reproduce every non-timing output field, retain 8 passing targeted tests, and keep V0.3 official; do not save research weights.
- [ ] Next study should separate role-binding from word/prefix coverage with **new pre-frozen lexical, syntax and meaning splits**, matched compute and sufficient source-seed independence. Test explicit semantic-slot supervision versus direct QA with appropriate simple baselines, and full older-skill retention.
- [ ] Treat the 46/48 polarity result as a **narrow exposure intervention**, not evidence of broad compositional understanding. Do not scale parameters, extend training or deploy to production before robust role-binding and retention are independently verified.

## After V0.27 — Build relational competence incrementally, not as a long answer string

- [x] Freeze and evaluate a small relation-record curriculum against direct QA at equal synthetic sentence exposures, optimizer steps, source initialization and rehearsal schedule; document unequal supervised answer-byte budgets.
- [x] Measure all-four correctness, per-role accuracy, strict record-format validity, new-name and word-position stress, an oracle-derived catalogue of answerable and unanswerable questions, and earlier-task sentinels.
- [x] Reproduce V0.27 non-timing metrics exactly. **Negative result:** 0/160 held-out complete relation records vs 29/160 direct QA; reject automatic multi-slot-record training as the next release pathway.
- [ ] Next **single gated study**: separately diagnose output-string learnability (copy/complete a record without interpreting a sentence), then learn one semantic slot, then a two-slot agent–patient relation. Control target length/output-byte supervision and use actor–patient swap counterfactuals, novel pairs and unknown-answer controls. Stop if simpler stages do not transfer.
- [ ] Distinguish deterministic *oracle-supplied* questions and answer resolvers from genuine *model-generated* questions. Test autonomous question selection only after the model can reliably extract an independently verifiable fact; measure correctness, answerability and appropriate abstention.
- [ ] Use independently initialized models and a full older-skill retention gate before claiming generalization or releasing improved weights. Continue to favor small CPU experiments, clear negative results and no architecture growth without evidence.

## After V0.28b — Retention-constrained incremental curriculum

- [x] Stop simultaneous four-slot teaching as the default. Resume **one pattern at a time** with gated, stage-by-stage promotion.
- [x] Establish V0.28b first pattern: active agent extraction; frozen 40 train, 24 disjoint recombination validation, independent 26-example final and 6 unseen-name stress; two optimizer seeds and old-skill rehearsal.
- [x] Measured **40/40 train and 24/24 validation** by step 80 in both seeds, starting from 0/40 and 0/24; do **not** call this full mastery because old action skills regressed beyond tolerance. Independent final remained untouched.
- [ ] Before teaching the next pattern, compare *predeclared stronger/balanced old-skill rehearsal* against V0.28b, with the same source and independently scored older skills. Require single-skill transfer **and** strict retention. Do not merely add new-task repetitions.
- [ ] Only once stage one passes, teach the second single skill (patient extraction) while replaying mastered agent and older skills; then separately test role-swap composition. Later: voice alternations, polarity and unknown information. Advance one gate at a time.
- [ ] A genuine model milestone also requires independent source-initialization replications, novel vocabulary/structure tests, and fuller historical retention. Synthetic fixed-position agent accuracy alone is insufficient.
- [ ] Keep GPU, model size and production architecture unchanged until evidence supports a change.

## After V0.29 — Stop adding new patterns until previous skills survive

- [x] Frozen V0.28b single-skill agent teaching (40/40 trained and 24/24 unfamiliar combinations by 80 updates in both optimizer seeds).
- [x] Identify stage-one blocker: older first_action / last_action roles regressed; no sealed final test and no release or research checkpoint.
- [x] Test one fixed-budget replay intervention (V0.29: 50% old vs V0.28b 25% old); **negative** — both seeds reacquired agent accuracy by step 160 but old action retention still failed.
- [ ] **Next single research gate:** audit source baseline and role composition of training replay; preregister a *targeted* older-action rehearsal comparison (with appropriate data/compute controls), not another generic replay-ratio sweep. Report per-role regressions.
- [ ] First stage must preserve old skills **and** pass a genuinely independent event/name transfer test before any second pattern is taught. Independent final of the V0.28b/V0.29 family remains unopened.
- [ ] Once agent and older skills are stable, add *patient* as a separate lesson, keep agent in rehearsal, and evaluate role swaps. Only then study voice, negation and multiple relationships and later question generation.
- [ ] Create next-stage *research-only checkpoint* only after both seeds pass preregistered transfer/retention gates. Maintain original V0.3 official weights and avoid additional infrastructure or model-size growth.

## After V0.30 — Establish a reliable mastery inventory

- [x] Identify a concrete replay sampling defect: V0.28b/V0.29 old-order sampling restricted each 840-entry training role pool to the first 12 entries, with no explicit role-wise coverage audit.
- [x] Freeze and execute a matched V0.30 first12 vs full840 study with the **same new agent examples, old-order role choices, QA/copy replay, optimizer, two seeds and total CPU updates**.
- [x] Independently confirm the first12 arm **exactly reproduces V0.28b** at steps 80/160/240. All 12 targeted tests for V0.28b–V0.30 pass.
- [x] Preserve **negative outcome**: full-pool replay may improve some historical scores but did not pass old-skill retention in either seed. Source baseline on 32-case role diagnostics was weak (first_who 26, last_who 0, first_action 17, last_action 17); there is no evidence all earlier patterns were mastered.
- [ ] **Stop optimizing on the repeatedly exposed V0.28b validation and original eight-item sentinels.** New experiments need newly frozen independent skill definitions/splits with enough variation to reveal position/lexical shortcuts.
- [ ] **Stage 0: competency ledger.** Audit which capabilities in the official V0.3 and historical V0.10 sources truly passed independent, held-out mastery gates. Label each pattern *mastered*, *partially learned* or *unlearned*. Monitor weak skills but apply strict retention requirements only to independently demonstrated competencies.
- [ ] **Stage 1:** teach exactly one fundamental pattern at a time, including counterfactual role swaps and unfamiliar vocabulary in the split design. Require fresh generalization, explicit older-skill retention and replication before allowing Stage 2.
- [ ] Correct the 12-of-840 rehearsal restriction in any new curriculum, but treat full-pool sampling as a tested *candidate*, not a proven anti-forgetting solution. Consider role-stratified replay only under a new frozen study, not another unbounded rehearsal sweep.
- [ ] Hold source and official V0.3 weights unchanged until the full mastery gate is passed. No new architecture, model scale, questions module, or production integration without demonstrated benefit.

## After V0.31 — Track patterns, verify skills

- [x] Establish a canonical [pattern ledger](PATTERN_LEDGER.md) distinguishing recurring patterns, observable skills and verified independent mastery.
- [x] Audit official V0.3 and archived research V0.10 independently on a frozen read-only corpus, separating familiar Who?/Action? behavior from leading-prefix robustness, two-event order and copying. Repeat the audit exactly; publish raw results, protocol and tests.
- [x] Reject retrospective mastery claims based only on being taught a topic or scoring 100% on exposed validation. No audit pattern is certified mastered.
- [ ] **Proposed next experiment — P01-a:** Start from **official V0.3**, not an unpromoted research model; teach only actor identification under new grammatical leading contexts. Freeze all training/validation/final partitions **before training**, with role swaps, novel recombinations and linguistic variants that do not duplicate V0.31 probes.
- [ ] Continue monitoring and explicitly retaining the official checkpoint's confirmed familiar Action? performance and simple language behavior; do not claim full multi-pattern preservation from tiny historical sentinels.
- [ ] Gate new pattern introduction on per-format fresh generalization, an independent sealed final, and preservation of older established capabilities. Only then move to action/role composition, patient, voice, negation and eventual question generation.
- [ ] Keep model size, source checkpoints, infrastructure and release weights unchanged unless clear, reproducible evidence supports a change.

## 2026-11-05 — V0.42 adjudicated; active V0.43 read-only

- V0.42 status: **COMPLETED_WITH_DEVIATION; PROVISIONAL / NOT CERTIFIED**. Retain the unmodified a3 label `OFFSET_HELPS` (6 offset-only durable) and overall label `CYCLE3_NOT_RELIABLY_LEARNED_UNDER_THIS_SETUP` (6/10 offset and 0/10 no-offset durable). No relabeling or retroactive tolerance.
- Control 4201 had scientific numeric differences beyond wall-clock. A shell pipeline masked the failed control assertion; dependent training proceeded despite the STOP condition. Fully published JSONs do not resolve this deviation.
- **Next: V0.43 read-only analysis of existing 20 records**, no training, reruns, workflow launches, protocol changes or model weights.
- Future infrastructure lessons only: `set -o pipefail` on all gated shell steps, separate control prerequisite job with `needs` and `if: success()`; preregister any outcome-level control with first-pass index, durable flag and terminal T2 tolerance. Hosted runners were not bit-exact on control.
- **Transfer remains BLOCKED**, as do replay/successor/T3. The official V0.3 release remains unchanged.
