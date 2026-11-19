# Non-school theme sentence construction — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Step 5. Build sentences from components using vocabulary from the non-school
themes found in the project's own KICD G5–G9 data: Environment, Health and
Hygiene, Our Culture, Technology, Culture and Heritage, Health and Wellness,
Career and Life Skills, Environment and Conservation, Social Issues,
Technology and Innovation. All exercises are original deterministic items; no
copyrighted PDF text is used (`research/arena-english-resources/REPORT.md`).

- "Make a sentence: trees / protect / soil." -> "Trees protect the soil."

Train and held-out component combinations are disjoint; unseen vocabulary is not
claimed (earlier steps showed it fails).

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Construction on held-out combinations | >= 95% exact match |
| Transformations, word classes, roles, greetings, cue-free | each >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method

Same architecture and frozen tokenizer, deterministic local labels, no teacher
model, no exam data in gradients. Rehearse every accepted skill and early letter
rows. Fresh AdamW, steps and LR in `plan.json`.

## Outcome (2026-11-19)

Accepted: `V2/themes/construction`, weights `0443e837…`, construction **95%** on
held-out theme combinations; all prior exams ≥97.4%; retention +0.339 inside
+0.40 scope. Two earlier candidates were rejected (0% then 23%) — the first
used an ungrammatical answer rule ("Water protect the soil"), the second gave
the new task too small a share of training. Both failures and their fixes are
recorded here.
