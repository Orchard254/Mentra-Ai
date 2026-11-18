# Next lesson plan — surface-form independence (pre-registered)

Status: **planned, not started**. Written before any candidate is trained so the
acceptance bar cannot be moved after seeing results.

## Goal

Teach the student to perform a taught operation regardless of **how the request is
worded** and **whether an answer cue is present**. This targets the limitation
measured on the accepted consolidated student: it fills frames correctly but is
bound to the exact prompt wording, argument shape and `Student: ` cue seen in
training.

## Evidence that motivated it

- Correct: "Make a sentence with cat and mat." -> "The cat is on the mat."
- Incorrect: "Write a short paragraph about: cat/mat, dog/pen" -> duplicated
  sentences, because that wording always appeared with three pairs in training.
- Incorrect/ messy: a bare prompt without the trailing `Student: ` cue.

## Acceptance criteria (fixed before training)

| # | Criterion | Bar |
|---|---|---|
| 1 | Unseen wording + unseen words: request rephrasings of a taught operation with word pairs never seen together | >= 95% exact match |
| 2 | Argument-count independence: two-pair and three-pair requests accepted under every taught paragraph wording | >= 95% exact match |
| 3 | **Cue-free answering: bare prompt with no `Student: ` suffix, evaluated by exact match on held-out words** | **>= 95% exact match** |
| 4 | No regression on the four existing exams (G1 sentence, G2 paragraph, G3 composition, G4 SMS) | each >= 95% |
| 5 | Native weight update, complete declared step budget, exact parent lineage | required |
| 6 | Retention policy for this new skill lesson | default +0.25 (the +0.60 tolerance is consolidation-only) |

A candidate failing any criterion is rejected; the accepted student is preserved.

## Method constraints

- Same architecture, frozen 4096-ID tokenizer, no larger or external model.
- Curriculum-only, deterministic local labels with verified provenance; no
  teacher model and no exam failures used as teaching data.
- Train/dev wordings and word combinations disjoint. The dev sets are the
  acceptance exams and are never used for gradient updates.
- Required small code changes, to be tested explicitly:
  - `answer_windows` already accepts `answer_prefix`; expose it through
    `LanguageOptions` and the trainer so cue-free rows can be answer-masked.
  - The exam helper hard-codes `Student: `; add a cue-free exam path used only
    for criterion 3.
- Optimizer handling: fresh AdamW on continuation, learning rate declared in the
  plan before the run.

## Honest scope

Passing this plan would show generalization across *surface form* on the taught
operations. It would **not** establish open-ended language understanding,
conversation, or comprehension. That boundary stays in the result sheet.
