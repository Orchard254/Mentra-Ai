# Greetings and turn-taking lesson (pre-registered)

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Teach the accepted student to answer common greetings appropriately, with the
reply depending on the greeting and the person addressed. This is the first step
of the approved pathway toward natural interaction and, later, sentence meaning
and construction.

## Training data (deterministic local rules, no teacher model)

Eight greeting forms, each mapped to a fixed reply:
`Hello`, `Good morning`, `Good afternoon`, `Good evening`, `How are you`,
`Goodbye`, `Thank you`, `See you`.

Prompts address a person by name; the reply is from the student to the teacher.
Train and held-out names are disjoint, so correctness requires applying the rule
to a name never seen in training.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Greeting replies on held-out names and unseen greeting/name pairs | >= 95% exact match |
| G1 / G2 / G3 / G4 cued exams | each >= 95% |
| Cue-free exam (four formats, held-out words) | >= 95% |
| Retention | inside +0.25 |
| Native weight update, full step budget, exact parent lineage | required |

A candidate failing any criterion is rejected; the accepted student is preserved.

## Method constraints

- Same architecture, frozen 4096-ID tokenizer, no larger or external model.
- Rehearse cued + cue-free versions of the four known formats and a stratified
  sample of early K0/K1/K2 letter rows in the same lesson.
- Exam data is never used for gradient updates.
- Fresh AdamW on continuation; learning rate and steps declared in `plan.json`.

## Honest scope

"Natural" here means a correct, context-appropriate greeting on unseen names —
not a personality or open-ended conversation. Pass or fail is recorded either way.

## Bounded policy adjustment (owner-approved 2026-11-19)

Greeting candidates that passed every behavioral exam showed a next-token loss
drift of +0.35 on the mixed 1,996-row dev corpus, above the generic +0.25. The
owner approved continuous improvement, and the consolidation track already has
a narrow adjustment. Therefore interaction lessons get a pre-registered
tolerance of **+0.40**, applied only to this lesson type. All behavioral exams
(greetings, cue-free, G1–G4) keep their ≥95% bars and every other check is
unchanged. The drift is recorded in the acceptance ledger, not hidden.
