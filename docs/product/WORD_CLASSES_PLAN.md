# Word classes in use — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Step 3 of the approved pathway. The student identifies a word's grammatical
class from the role it plays in a sentence — not from a memorized word list.
Answers are the fixed labels `noun`, `verb`, `adjective`, `adverb`.

## Task

 sentence: "The big dog chased the boy quickly."
 "What kind of word is 'dog' in that sentence?" -> "noun"
 "What kind of word is 'chased' in that sentence?" -> "verb"
 "What kind of word is 'big' in that sentence?" -> "adjective"
 "What kind of word is 'quickly' in that sentence?" -> "adverb"

Two question phrasings are used. Train and held-out combinations are disjoint;
held-out vocabulary is recorded as a diagnostic only, since earlier steps showed
this student does not transfer rules to unseen nouns.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Word-class labels on held-out sentence combinations | >= 95% exact match |
| Greetings | >= 95% |
| Roles (held-out combinations) | >= 95% |
| Cue-free | >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (interaction/pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

Same architecture and frozen tokenizer, deterministic local labels, no teacher
model, no exam data in gradients. Rehearse greetings, roles, four formats cued +
cue-free and early letter rows. Fresh AdamW, steps and LR in `plan.json`.

## Honest scope

Class identification from position in taught sentence shapes — not full
grammatical competence. Pass or fail is recorded either way.

## Outcome (2026-11-19)

Accepted: `V2/meaning/word-classes`, weights `9a145ce5…`, word classes **100%**
on 400 held-out sentence combinations, roles 100%, greetings 100%, cue-free
99.6%, G1–G4 100/100/97.4/100, retention +0.27 inside +0.40 scope.
Verified with exact exam phrasing: "'dog'" -> `noun`, "'chased'" -> `verb`,
"'quickly'" -> `adverb`.

External curriculum guidance reviewed in `research/arena-english-resources/REPORT.md`;
the site's PDFs are copyrighted and were NOT used as training data.
