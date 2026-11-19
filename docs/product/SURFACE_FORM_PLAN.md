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

## Outcome of the broad attempt (recorded 2026-11-19)

Two candidates were trained under the criteria above and both were rejected by
the ledger. Best results: unseen wording 68%, argument count 92%, cue-free 90%,
retention +4.35 (first run) / +0.16 (second run with letter rehearsal). The
accepted student was never replaced. Diagnosis: the small model binds wording to
answer rather than abstracting the operation, and more wording diversity diluted
learning without fixing it.

## Narrowed follow-up: cue-free only (pre-registered before training)

Because cue-free answering is both explicitly requested and achievable, a
narrower candidate is registered here with the same integrity rules:

| Criterion | Bar |
|---|---|
| Cue-free exact match on the four existing held-out exams, unseen words | >= 95% each |
| The four existing cued exams — no regression | >= 95% each |
| Retention | default +0.25 |
| Native update, full budget, exact parent lineage | required |

Training uses cued + cue-free variants of the four known formats plus letter
rehearsal. The two rejected broad attempts remain as the honest record; this
follow-up does not change their verdicts or move their bars.

### Verdict (2026-11-19)
`V2/KICD/surface-form/cue-free` was **accepted** by the ledger: cue-free 98.5%,
cued exams 100% / 100% / 97.4% / 100%, retention +0.164 (inside +0.25). Weights
`b9205039…`. The `Student:` cue is no longer required; a trailing newline is.
The broad surface-form goal remains unmet and is recorded as such.
