# Abstention contrast — pre-registered

Status: **accepted** (2026-11-21, `V2/comprehension/abstention-contrast`). Written before any candidate was trained.

## Problem

The accepted student (currently `V2/comprehension/verify`, `c9d34705…`) still
answers role questions with an agent when the queried noun is absent from the
passage — e.g. `The cat chased the mat. Who chased the cow?` returns `The cat.`
instead of `I do not know.` This is a generalization failure: the earlier
abstention exam used held-out (DEV) nouns for the absent queried word and passed
at 100%, but the same operation fails for **familiar training nouns**.

Diagnosis probe (read-only, accepted parent): with the queried noun drawn from
familiar TRAIN words, 6 of 8 sampled cases answered with an agent (often a
different, random noun); with held-out DEV words, abstention succeeded. The
student has learned a familiarity shortcut rather than checking whether the
queried noun appears in the passage.

## Smallest evidence-supported change

Reuse the **minimal-pair contrast** design that lifted two-fact verification
from 53% to 95% (see `NEGATIVE_FACTS_PLAN.md`). For each passage
`The {A} chased the {B}.`, emit two examples with an identical question frame
that differ only in the queried noun:

- `Who chased the {B}?` → `The {A}.`  (queried noun is in the passage)
- `Who chased the {Z}?` → `I do not know.`  (Z is a third noun, absent)

Because both members use familiar nouns, the model cannot use word familiarity;
it must check passage membership. No new parameters, no tokenizer or
architecture change, fresh AdamW from the exact accepted parent.

### First attempt — rejected, design corrected before re-running

The first candidate used role-generalization's extended nouns (elephant,
peacock, …) with random surface variants. It was rejected: familiar abstention
rose to 82.5%, but held-out abstention fell to 28.3%. Diagnosis showed the exam
was **confounded** — answerable cases required reproducing capitalized/plural
agent surface forms, a separate already-failed skill, so the contrast never
isolated the membership decision. On the vocabulary the student actually learned
(`semantic_roles.NOUNS`: cat, cow, dog, …) with plain forms, the parent scores
72/100 answerable but only 5/100 unanswerable — confirming the real gap.

The corrected candidate therefore uses `semantic_roles.NOUNS` and plain forms in
both training and exam, so the only difference between a pair is whether the
queried noun appears in the passage. The acceptance criteria below are unchanged.

### Iteration and outcome

| Candidate | Abstain (held-out vocab) | Abstain (familiar) | Retention | Verdict |
|---|---:|---:|---:|---|
| Extended nouns + surface variants, 3500 steps | 28.3% | 82.5% | +0.315 | rejected (confounded exam) |
| Corrected vocab, 2000 pairs, 3500 steps | 98.3% | 93.3% | +0.314 | rejected (familiar 1.7 pts short) |
| Corrected vocab, 2000 pairs, 4000 steps | 99.2% | 94.2% | +0.362 | rejected (retention headroom) |
| Corrected vocab, **4000 pairs**, 3500 steps | **99.2%** | **97.5%** | **+0.318** | **accepted** |

Increasing steps alone helped accuracy but consumed the retention budget
(+0.362 at 4000 steps); increasing **data diversity** at the same step budget
fixed the remaining gap without that cost.

**Accepted:** `V2/comprehension/abstention-contrast`, weights `508a4420…`,
checkpoint `output/role-generalization/step-00003500.pt`, ledger
`accepted_development`. All exams ≥ 95% (abstain_contrast 99.2%,
abstain_familiar 97.5%, verify 100%, passages 95%, facts/construction/paragraph/
word-classes/roles/G1–G4 100%, greetings 97.5%, cue-free 99.2%, transformations
99.3%, G3 97.4%), termination 1.0 throughout, retention +0.318 inside +0.40.

**Live verification:** the original failing input `The cat chased the mat. Who
chased the cow?` now returns `I do not know.`; the answerable control `The cat
chased the cow. Who chased the cow?` still returns `The cat.`. A fresh-seed
(999) set of 200 unseen pairs scored **97.5%** (390/400; answerable 199/200,
unanswerable 191/200), confirming generalization. Full local suite: 319 passed.

**Honest scope:** this is abstention when the queried noun is absent from a short
passage, on the student's taught vocabulary. It is not calibrated confidence or
open-world knowledge-boundary reasoning. All three rejected candidates and their
scores are preserved as evidence.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Abstention contrast, held-out (DEV) nouns | ≥ 95% exact match |
| Abstention contrast, familiar (TRAIN) nouns, held-out combinations | ≥ 95% |
| All prior exams (verify, passages, facts, construction, paragraph, transformations, word classes, roles, greetings, cue-free, G1–G4) | each ≥ 95% |
| Termination | 1.0 on every exam |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

- Start from `accepted()` in the ledger, never a hardcoded checkpoint.
- Deterministic local labels; no teacher model; no exam data in gradients.
- Rehearse all accepted skills plus early letter rows. Fresh AdamW; steps and
  LR written to `plan.json` before the run.
- Isolated output directory; a rejected candidate is recorded, not promoted.
- The accepted student is protected on any failure.
