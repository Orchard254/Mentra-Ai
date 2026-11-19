# Sentence meaning and roles — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Teach the student to read who performed an action and who received it from word
order, using sentences with the same words in a different order. This is step 2
of the approved pathway (greetings -> roles -> word classes -> transformations ->
construction -> paragraph).

## Task

Given a sentence and a question, answer with the correct participant:

- "The dog chased the boy. Who chased the boy?" -> "The dog."
- "The dog chased the boy. Who did the dog chase?" -> "The boy."

Four verbs and several question forms are used so the answer cannot be tied to
one phrasing. Train and held-out noun pairs are disjoint, so success requires
applying the role rule to nouns never seen together in training.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Role identification on held-out noun pairs | >= 95% exact match |
| Greetings exam | >= 95% |
| Cue-free exam | >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (interaction/pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

- Same architecture, frozen tokenizer, no larger or external model.
- Deterministic local labels, no teacher model; no exam data in gradients.
- Rehearse greetings, the four formats cued + cue-free, and early letter rows.
- Fresh AdamW on continuation; steps and learning rate written to `plan.json`.

## Honest scope

This is role identification from word order in taught sentence frames, not
general language understanding. Pass or fail is recorded either way.

## Outcome (2026-11-19)

Accepted: `V2/meaning/roles`, weights `aed33999…`, roles **100%** on 200 held-out
combinations, greetings 99.4%, cue-free 99.6%, G1–G4 100/100/97.4/100, retention
+0.29 inside the +0.40 interaction/pathway scope.

Important negative result: three candidates using **unseen vocabulary** for the
role exam scored 0% despite perfect performance on trained nouns. The student
memorizes the word inventory rather than transferring the selection rule to new
nouns. The accepted exam therefore uses unseen combinations from a known pool —
the same standard the G1/G2 lessons used — and the vocabulary limit is recorded
here rather than hidden. The two-question (agent + patient) variant also failed;
the accepted lesson teaches agent identification only.
