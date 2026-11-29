# Weight-space programming track — preregistered first question (2026-11-29)

> **PAUSED 2026-11-29.** Notes and failures are preserved; the label-free implementation is frozen
> and unexecuted. No weight-space experiment is authorized. See `V2_RESEARCH_STATUS.md` for the
> direction decision and `NOVEL_LABEL_BOTTLENECK_PLAN.md` for the active design.

**Status:** preregistered research track, no execution authorized by this document. It runs
separately from the active margin lesson and never modifies accepted `c91a3c2d…`.

## First research question

Can one genuinely new relational capability be installed into a **copy** of the accepted student's
weights, using only knowledge the student already has, and still retain everything it already
knows?

## Why this question is grounded here

- **SOURCE-VERIFIED**, `BINDING_READOUT_RESULT.md:16`: a frozen-base adapter reached train accuracy
  **0.495**; `BINDING_READOUT_RESULT.md:27`: “frozen states carry subject identity (1.000
  decodable) but not which chain belongs to it.” Abolishing the readout and writing weights does
  not by itself supply a missing relation.
- **STORED CLAIM** (memory:1231, from the same record): the opt-in binding readout failed
  0.4917 held / 0.5031 sanity; base unchanged.
- Existing governed precedent: **SOURCE-VERIFIED**, `src/mentra/training/language.py:150`
  requires `action == 'request_weight_update'`. Directed updates are allowed only with verified
  source/target IDs and bounded steps.

The recent preprints named by the owner make the idea credible but are not evidence for Mentra.
No claim is imported from them.

## Capability chosen for the first test

The mapping is **fixed before measurement**: `reptile → animal`. The test confirms it is absent
from receipt-verified category→superfamily facts. It composes two things the student already
knows: the category fact format, and the `animal` superfamily learned from `mammal`, `bird` and
`amphibian`. It is a new relationship, not a rehearsal of a taught one.

Baseline is measured with `scripts/weight_space_baseline.py` on development-only names, trained and
held phrasings, balanced yes/no. Preregistered screen: the selected mapping must score at most
**0.55** on both phrase sets. If it fails, the stage stops and reports; switching mappings after
seeing the result is forbidden. `mammal → animal` is measured only as an exam-format positive
control, and `fish`/`insect` only as diagnostics — none may be substituted for the selected mapping.

## Stages (declared before any edit)

| Stage | Action |
|---|---|
| Baseline | Record accepted weights SHA and all nine prior-skill scores plus the new-mapping exam. |
| Select | Fix the new mapping and the held-out subjects/phrasings before any inspection. |
| Inspect | Read-only locate where category→superfamily is represented; record layer and pathway evidence. |
| Edit | On a **copy**, apply one explicit, minimal, recorded weight edit. No new parameters, no external memory, no inference-time rule. |
| Test | Score unseen subjects, unseen phrasings, balanced yes/no and same-family hard negatives. |
| Retention | Re-run all nine accepted skills and the parent-letter check. |
| Compare | Score the untouched checkpoint on the same exam; edited checkpoint must win without retention loss. |

## Fixed gates

- New-mapping exam accuracy ≥0.90 on unseen subjects and phrasings; yes/no recall ≥0.95 each.
- All nine prior skills ≥0.95; parent letter-loss increase ≤+0.40.
- Random-mapping edit control (e.g. `reptile → plant`) must fail the same exam.
- The edited checkpoint must be the only source of the answer through the ordinary inference path.
  A lookup table, external memory, rewrite of the exam, or runtime rule is an automatic FAIL.
- ≥2 independently chosen mappings must pass before any general claim; one success is a single
  observation, not a mechanism.

## Exam correction — preregistered after the failed screen, before calibration

The first baseline used `X is a category. Is X in the group?`; its known positive control reached
only 0.633 on held phrasings, so the instrument — not the mapping — was invalid. The mapping stays
fixed at `reptile → animal`; no diagnostic category may be substituted.

A read-only calibration will compare a **fixed set** of prompt forms, all built from training-
attested phrasing families:

- F1 direct category statement + superfamily question (the original form).
- F2 two-hop parent form: `X is a young parent. The parent is a category. Is X in the group?`
- F3 two-hop form with the category restated: `X is a category. The category is a kind of thing.
  Is X in the group?`
- F4 three-hop form with the category→group fact omitted at the answer: the full taught passage
  except the final third fact.

Selection rule, fixed before running: choose the form with the **highest held-phrasing accuracy on
the known `mammal → animal` control**, provided that accuracy is ≥0.90 and that `fish`/`insect`
diagnostics are ≤0.55 with the same form. If no form satisfies both, stop and report; do not
relax the bar. Tie-break by the smaller gap between trained and held control accuracy. All forms
and their scores are preserved in an immutable artifact; the selected form is then written into
the baseline script before the mapping is remeasured.

### Calibration outcome — F1 fixed before remeasurement

The fixed-set calibration returned F1 eligible: control 0.900 held / 0.967 trained, diagnostics
≤0.500, selected `reptile → animal` 0.500 on both phrase sets. F4 was rejected because it states
the answer in the prompt (diagnostics 0.967). **F1 is now the only exam form used for the baseline
remeasurement** (`scripts/weight_space_exam_calibration.py`, `WEIGHT_SPACE_CALIBRATION_RESULT.md`).
The mapping remains fixed at `reptile → animal`; the screen remains ≤0.55.

## Read-only inspection stage — preregistered before the baseline result

This stage runs only if the baseline screen passes. It produces no edit and no candidate weights.

- **Capture rule learned from the failed probe:** use the existing final-token, batched, cached
  capture in `scripts/multisubject_probe.py`; never the first token of a multi-token subject.
- **Stimuli:** single-fact prompts with development-only names, balanced true/wrong superfamily
  questions, trained and held phrasings, for verified categories (positive control) and the fixed
  selected category. No superfamily word appears in the statement.
- **Measurements per layer (0–3):** ridge decodability of the asked superfamily from the final
  subject token; shuffle-label control; cross-category transfer (train readout on verified
  categories, test on the selected one); explicit per-layer provenance, class order and subject
  token lengths.
- **Immutable artifact:** timestamped output directory, no overwrite, dependency and tokenizer
  hashes, source and checkpoint hashes.
- **Decision rule:** an edit is considered only if verified categories are decodable at some layer
  (instrument works) while the selected category is not, and the shuffle control stays under the
  measured baseline + 0.05. Otherwise the track stops and records why.

## Subject-disjoint inspection — preregistered after the failed inspection, before running

The first inspection reused development names in both probe halves and failed its 0.90 instrument
bar. Corrected design, fixed before execution:

- **Subjects:** probe readout is trained only on `TRAIN_NONCE` names; capture position is selected
  on a disjoint `TRAIN_NONCE` validation half; final evaluation uses only `DEV_NONCE` names, never
  seen by the readout. The three subject sets are asserted disjoint.
- **Fixed capture candidates:** P1 final token of the queried subject's second occurrence; P2 final
  token of the category word; P3 final token of the prompt. All read the same F1 prompts at block
  outputs L0–L3, with the batched final-token helper pattern and no first-token capture.
- **Position rule:** choose the candidate with the highest validation accuracy on the known
  `mammal → animal` control. It qualifies only at ≥0.90. If no candidate qualifies, stop; do not
  lower the bar or test the selected category.
- **Final readout:** train on the full `TRAIN_NONCE` set with the chosen position, evaluate on
  `DEV_NONCE` subjects for verified categories and for the fixed `reptile → animal` mapping.
- **Decision rule:** edit is eligible only if validation control ≥0.90, verified decodability on
  unseen subjects ≥0.90, selected category ≤ its baseline + 0.05, and shuffle ≤ baseline + 0.05.
  Any failure stops the track with the result preserved.

## Minimal edit program E1 — preregistered before the final inspection result

If and only if the subject-disjoint inspection clears all three gates (control ≥0.90, selected
category absent, shuffle within bar), the first edit is fixed as follows:

- Work only on a **copy** of `c91a3c2d…`, stored outside Git. Preserve the parent checksum and the
  full edit program in an immutable artifact.
- **Edit:** adjust the input embedding rows for the token IDs of the new category string toward the
  mean of the corresponding rows of verified categories from the SAME superfamily. Interpolation
  factor α = 1.0, no new parameters, no change to the output head, tokenizer, architecture or
  inference path. The tokenizer must round-trip the category strings before the edit is applied.
- **Control arm:** identical procedure using categories from a DIFFERENT superfamily; it must fail
  the same exam.
- **Gates, unchanged:** new-mapping exam ≥0.90 on unseen subjects and phrasings, yes/no recall
  ≥0.95 each, all nine prior skills ≥0.95, letter-loss increase ≤+0.40. A lookup table, external
  memory or inference-time rule is an automatic failure. No promotion from the edited candidate;
  one successful mapping is one observation, not a general mechanism.

If any gate fails, the edited copy is retained as a negative artifact and the track stops.

## Causal-use test — preregistered before execution

The subject-disjoint inspection found the fixed mapping decodable (1.000) but behaviorally unused
(0.500). The next bounded step tests **use**, not storage. Read-only, no weight or training change.

- **Position fixed:** block L1, final prompt token — the position selected by the validation
  control in the subject-disjoint inspection.
- **Same-query / opposite-answer contrast:** for a fixed subject and fixed question family
  (`animal`), the source passage uses the category under test and the target passage uses a
  verified category from a different superfamily. Expected answers: `yes` vs `no`. F1 phrasing,
  both trained and held variants, unseen `DEV_NONCE` subjects.
- **Intervention:** replace the L1 final-prompt hidden vector of the target with the vector captured
  from the source. Measure the next-token logit difference between the `yes` and `no` answer
  tokens before and after the patch. No generation from another model, no external memory.
- **Controls:** positive patch from a verified `mammal → animal` source must flip the target;
  shuffle patch from an unrelated subject/category must not; random-mapping patch (source category
  assigned a false family) must not.
- **Fixed gates:** positive-control flip rate ≥0.90; selected `reptile → animal` flip rate ≥0.90;
  shuffle and random-mapping flip rates ≤0.10 each. All gates must pass; any failure is recorded
  as a negative result and no further claim is made. No promotion, no weight edit.

## Corrected causal-use test — preregistered before execution

The first causal test failed its positive control and did not record pre-patch answer eligibility.
Fixed design, before any further run:

- **Fixed candidate grid:** layers 0–3 × positions `subject` (final token of second occurrence),
  `category` (final token of the category word), `last` (final prompt token).
- **Eligibility metric:** for each pair record the pre-patch yes/no logit difference. A pair is
  eligible only if that difference is ≤0. Flip means eligible and post-patch difference >0. Report
  eligible count, flip rate over eligible pairs, and mean logit delta. A candidate with fewer than
  10 eligible validation pairs cannot be selected.
- **Validation:** on a fixed 8-subject half of `DEV_NONCE`, using the positive source
  `mammal → animal` against a `tree → animal` target. Select the candidate with the highest
  validation flip rate; it must be ≥0.90. If no candidate qualifies, report
  `NO_VALIDATED_INTERVENTION` and stop the weight-space line pending an owner decision.
- **Final test:** on the disjoint 7-subject half, same procedure for positive, selected
  `reptile → animal`, shuffle and random-mapping controls.
- **Gates, unchanged:** positive ≥0.90, selected ≥0.90, shuffle ≤0.10, random ≤0.10, each with
  ≥10 eligible pairs. No edit, no training, no promotion; `c91a3c2d…` frozen.

## Final causal correction — preregistered before rerun

The zero-eligibility result was caused by a prompt-construction mismatch: causal prompts omitted the
trailing newline that `detailed_exam` appends, so answer logits were read at the question mark
instead of the answer position. With the newline, the same target generates `no.` as expected.

Single bounded correction, fixed before the rerun: append `\n` to every source and target prompt in
the causal test; keep the same 12-candidate grid, disjoint subject halves, eligibility rule,
≥10 eligible pairs, and all four gates. Eligibility is cross-checked against the greedy generated
answer for the prompt, not the logit gap alone. If no candidate validates after this correction,
the weight-space line is stopped permanently and an owner decision is required. No edit, no
training, no promotion; `c91a3c2d…` frozen.

## Corrected label-free inspection design — preregistered, AWAITS REVIEW (2026-11-29)

The owner-facing review found lexical leakage in the subject-disjoint inspection: the label was the
superfamily word printed in the question. That positive result is withdrawn. This design replaces
it and is **not authorized for execution until independently reviewed**.

**Question.** Does the hidden state encode a subject's category→superfamily relationship when the
superfamily word is absent from the prompt? This tests inferred knowledge, not question wording.

**Stimuli.**
- Prompt: `{subject} is a {category}.` plus a fixed label-free cue such as `Group:`; the
  superfamily word appears nowhere in the prompt.
- Label: the superfamily associated with the category (animal / plant / artifact), inferred from
  the category. Category words are from receipt-verified mappings only.
- Lexical-leakage control: replace the category word with a neutral nonce while keeping the same
  label assignment. A probe that succeeds here is reading prompt artefacts, not a relationship.
- Balanced labels, trained and held phrasings, subject-disjoint readout splits as before.

**Readout.**
- Readout trained on `TRAIN_NONCE` subjects, capture position selected on a disjoint validation
  half, final measurement on unseen `DEV_NONCE` subjects.
- Fixed candidates: layers 0–3 × positions subject-final / category-final / last prompt token.
- Position qualifies only if the known-category positive control reaches ≥0.90 on validation.

**Fixed gates, all required.**
- Known-category positive control ≥0.90 on unseen subjects.
- Shuffle-label control ≤ measured baseline + 0.05.
- Lexical-leakage control ≤ measured baseline + 0.05.
- Only if all three pass may the result be described as relationship information in hidden states.

**Scope.** Read-only, immutable artifact, full provenance and dependency hashes. No weight edit,
no training, no promotion, no causal intervention until this design passes review and its gates.
If it fails, the weight-space line closes rather than being re-instrumented again.

## Boundaries

- `c91a3c2d…` is never edited. Edited weights stay in a separate research directory, outside Git.
- No promotion from an edited checkpoint without a canonical decision and re-verified gates.
- Architecture changes (e.g. an explicitly editable knowledge structure) need separate owner
  direction; this first test edits the existing network only.
- Failures are preserved with their hashes and edit programs; no retry with tuned gates.
- The current 3-seed margin lesson continues unchanged; this track does not depend on its result.
