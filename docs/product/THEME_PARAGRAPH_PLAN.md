# Three-sentence theme paragraph — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Step 6 and final milestone. Write a three-sentence paragraph from a non-school
theme and three theme words, using the grammar and construction skills acquired
in steps 1–5.

- "Write three sentences about Environment using: tree, water, rain."
  -> "The tree is important. The water is useful. The rain is good."

Train and held-out word triples are disjoint. Every sentence follows the taught
article/verb/punctuation rules; labels are deterministic local rules.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Three-sentence paragraphs on held-out triples | >= 95% exact match |
| Construction, transformations, word classes, roles, greetings, cue-free | each >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Honest scope

A grammatical three-sentence paragraph built from taught frames and theme
vocabulary — not open-ended composition. Pass or fail is recorded either way.

## Outcome (2026-11-19)

Accepted: `V2/themes/paragraph`, weights `11f92a3b…`, paragraph **100%** on 60
held-out theme triples; construction 100%, transformations 98.7%, word classes
100%, roles 100%, greetings 97.5%, cue-free 99.6%, G1/G2/G4 100%, G3 97.4%;
retention +0.378 inside +0.40 scope. Verified live on Environment and Career
and Life Skills topics. This completes the approved pathway.
