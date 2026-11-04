# Mentra incremental roadmap

## V0.1 — Foundation (completed)
- [x] Initialized decoder-only Transformer, byte-level tokenizer, training and saved weights.
- [x] Local generation and smoke tests.

## V0.2 — Controlled language generation (demonstrated)
- [x] Deterministic sentence generator and separate train/validation/test sentences.
- [x] Data manifest, validation-selected checkpoint and held-out test.
- [x] Recognizable short sentences under restricted grammar.
- [ ] Larger, appropriately licensed corpus and fluency assessment.

## V0.3 — Bounded Teacher–Student learning (demonstrated)
- [x] Teacher planning protocol and deterministic local diagnostic teacher.
- [x] Optional Chat Completions-compatible teacher (unit tested, **not live-tested**).
- [x] Two question-answering skills with disjoint sentence splits.
- [x] Answer-only supervision, targeted lessons, QA and language rehearsal.
- [x] Checkpoint regression gates and validation-driven teaching decisions.
- [x] Held-out test run only after checkpoint selection.
- [ ] Live LLM teaching with approved provider, budget and usage terms.

## V0.4 — Scientific comparison (next)
- [ ] Compare adaptive teacher against fixed balanced curriculum at equal compute.
- [ ] Evaluate unfamiliar sentence formats, not only unseen template combinations.
- [ ] Freeze independent retention tests for language and QA across checkpoints.
- [ ] Expand curriculum only when narrow results hold up.

## Graduation rule

A skill is provisional until independent tests support transfer. Never hide regressions: preserve previous weights and evaluate new versions before promotion. Keep costs small and experiments reproducible.


## V0.5 — Constrained copying prerequisite (research milestone; no general model promotion)

- [x] Teach copying from the immediate prompt with disjoint training, validation and final-test strings.
- [x] Achieve 89/90 exact-copy matches on unseen 2–4-character strings under a nine-letter alphabet.
- [x] Retain old QA and language performance using validation-based regression gates.
- [x] Verify via post-hoc audit that copying alone does not yet transfer to unfamiliar actor or action extraction.
- [ ] Teach answer-span copying from short sentences with a new independent held-out evaluation.
- [ ] Test additional alphabets, word lengths, random seeds and new syntactic forms.
- [ ] Compare to a matched-compute baseline before arguing for teaching efficiency.

## V0.6 — First unseen-span extraction experiment (research only)

- [x] Train on synthetic sentences with words excluded from previous copying lessons.
- [x] Improve exact match on withheld new actor/action strings from 0/90 to 48/90.
- [x] Track previous QA/copy/language retention; save separate research weights.
- [x] Run post-hoc syntax-shift tests and report failures honestly.
- [ ] Teach varied syntactic structures using a fresh independent test set.
- [ ] Compare multiple seeds and fixed-curriculum baselines at matched compute.


## V0.7 — Unseen sentence-structure transfer (research only; not promoted)

- [x] Disjoint lexical splits and separate training, validation, and final-test syntax.
- [x] Retention-gated CPU training from V0.6 research weights.
- [x] Held-out final-test evaluation only after checkpoint selection.
- [x] Diagnose familiar-syntax lexical accuracy (277/384) versus withheld-syntax accuracy (2/192 on validation).
- [x] Preserve V0.3 as official; V0.7 as experimental.
- [ ] V0.8: study compositional grammar and novel combinations with new independent test sets.
- [ ] Recheck effects of 64-byte context, multiple seeds, and matched-compute curricula.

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

## V0.11b — Fresh-format reliability audit (complete)

- [x] Freeze novel format families, lexical splits and worst-family scoring before inference.
- [x] Evaluate two V0.10 research seed pairs (ordinary/contrastive) with counterfactually reversed two-event sentences.
- [x] Diagnose zero final four-of-four success and concentration of validation accuracy in one connective format.
- [x] Preserve official V0.3 and existing Library recovery archives; no redundant checkpoint packaging.
- [ ] Next: design new, untouched, pre-registered training and evaluation families with a meaningful family-floor objective and prior-skill retention checks.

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
