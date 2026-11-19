# Facts from context — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Teach the student to answer a question using a fact stated in a provided passage,
rather than from a memorized answer. This is the first bridge toward the longer
"read context, gather facts, reason" direction.

Step 1 (this lesson): single-fact passage.

- "Water is used for cleaning. What is water used for?" -> `cleaning.`

Four passage/question wording pairs are used; train and held-out
subject–purpose combinations are disjoint. Vocabulary comes from the project's
own non-school theme word pool; unseen-vocabulary transfer is not claimed
(earlier steps showed it fails). Answers are deterministic local rules.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Fact lookup on unseen passages (held-out combinations) | >= 95% exact match |
| Greetings, roles, word classes, transformations, construction, paragraph | each >= 95% |
| Cue-free | >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

Same architecture and frozen tokenizer, no larger or external model,
deterministic local labels, no teacher model, no exam data in gradients.
Rehearse all accepted skills and early letter rows. Fresh AdamW; steps and LR
written to `plan.json`. Honest scope: extraction from a provided passage, not
open-world knowledge or a retrieval loop.

## Outcome of step 1 (2026-11-19)

Accepted `V2/comprehension/facts`, weights `3092a6e1…`: facts **100%** on 60
held-out passages, every guard ≥97.4%, retention +0.188 inside +0.40. The first
candidate hit 100% facts but 94.7% transformations and was rejected; a slightly
larger transformation rehearsal fixed it without moving any bar.

## Step 2 — multi-fact passage (pre-registered before training)

Passages contain two stated facts with different subjects. Questions ask about
a specific subject, so the answer must come from the passage, not from memory.
Held-out subject–purpose combinations are disjoint from training.

| Check | Bar |
|---|---:|
| Questions on held-out multi-fact passages | >= 95% exact match |
| Step 1 facts, construction, paragraph, transformations, word classes, roles, greetings, cue-free | each >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 |
| Native update, full budget, exact parent lineage | required |

Honest scope: two-sentence passages, not open-world retrieval.

### Verdict (2026-11-20)

Accepted `V2/comprehension/passages`, weights `3b4c1070…`: passages **100%** on
60 held-out passages, facts 100%, construction 98.3%, paragraph 96.7%,
transformations 100%, word classes/roles/greetings 100%, cue-free 99.6%,
G1/G2/G4 100%, G3 97.4%; retention +0.281 inside +0.40. Verified live on
two-fact passages with exact inventory vocabulary.

Earlier candidates: 70% (original mix), 86.7% (higher task share), then 100%
once the two facts used **different templates** — same-template passages caused
ambiguous subject→purpose binding. Guard rehearsal was then restored to clear
all bars.

**Boundary:** the student requires the exact taught word forms. A hand-typed
probe using "Trees" instead of "tree" returned the wrong fact. Capitalisation
and inflection changes are not covered; unseen-vocabulary transfer remains a
known limitation.
