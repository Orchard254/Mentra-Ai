# Sentence transformations — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Step 4 of the approved pathway. The student changes a sentence's tense,
polarity or structure while keeping its meaning, using deterministic rules.

- "The dog chases the boy. Change to past tense." -> "The dog chased the boy."
- "The dog chased the boy. Change to negative." -> "The dog did not chase the boy."
- "The dog chased the boy. Change to a question." -> "Did the dog chase the boy?"

Five regular verbs and a known noun pool; train and held-out combinations are
disjoint. Unseen-vocabulary transfer is not claimed (it failed in earlier steps).

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Transformations on held-out combinations | >= 95% exact match |
| Word classes, roles, greetings, cue-free | each >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (interaction/pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

Same architecture and frozen tokenizer, deterministic local labels, no teacher
model, no exam data in gradients. Rehearse all accepted skills plus early letter
rows. Fresh AdamW, steps and LR written to `plan.json`. Honest scope: learned
sentence-shape rules, not general grammatical understanding.

## Outcome (2026-11-19)

Accepted: `V2/meaning/transformations`, weights `73614c15…`, transformations
**95.33%** on 600 held-out combinations; word classes, roles, greetings and
G1/G2/G4 100%, cue-free 99.6%, G3 97.4%; retention +0.357 inside +0.40 scope.
A first candidate at 2,000 steps reached 84.7% and was rejected; the accepted
run used 2,800 steps with the same pre-registered bars.
