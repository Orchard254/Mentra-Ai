# Original dataset specifications — next Mentra lessons (2026-11-19)

**Status: design only.** No dataset has been built, no candidate trained and no
source or training code changed by this document. Each spec must be
pre-registered (exam, bars, seeds, controls) before any training run, and each
lesson continues the last accepted V2 checkpoint with its exact parent lineage.

These four skills are **not yet trained** on the accepted V2 student. The
accepted V2 lessons to date cover interaction, identity, copying, greetings,
roles, word classes, transformations, cue-free answering and the G1–G4 output
formats. Punctuation/capitalization, articles, sentence-type labels and voice
are new.

Source of curriculum guidance: `REPORT.md` in this folder. The KICD designs and
the Arena PDFs were used **only as a skill outline / format inspiration**. All
items below are written from scratch from fixed local pools and templates; no
PDF exercise is copied or ingested.

## Shared rules (apply to every spec)

1. **Original, generated locally.** Items are produced by a deterministic
   generator from small fixed pools + templates declared in each spec. Labels
   are computed by a local rule function at build time, not by a teacher model,
   and are checked by a validation script before a dataset is frozen.
2. **Known-pool split, not unseen vocabulary.** The critical constraint in
   `REPORT.md` and `docs/product/SEMANTIC_ROLES_PLAN.md` is that this student
   scored **0% on unseen-vocabulary role exams** despite perfect trained-noun
   performance. Therefore every dev/exam item uses **only words seen in TRAIN**;
   novelty comes from new *combinations* of (template × fillers × target). An
   unseen-vocabulary probe may be logged as a diagnostic but is never an
   acceptance exam.
3. **Exact-match labels.** Answers are short, fixed strings. Exam answers follow
   the currently accepted cue convention: a bare label after the prompt with a
   trailing newline; the `Student: ` prefix is not required. No training-code
   change is assumed here.
4. **Separation and integrity.** TRAIN, DEV and the sealed exam are disjoint by
   combination; exam items never enter gradients. Rehearse already-accepted
   skills (greetings, roles, word classes, transformations, G1–G4 formats) to
   measure retention. Suggested bars: ≥95% exact match on held-out combos,
   retention inside +0.25 for a new-skill lesson (+0.40 for pathway-scope
   lessons), native weight update and full declared step budget. A failed
   candidate is rejected and the accepted checkpoint is preserved.
5. **Honest scope.** Each lesson teaches a deterministic identification/selection
   rule in taught sentence shapes — not general grammatical competence.

---

## Spec 1 — Punctuation and capitalization identification

Two item families in one lesson, both surface-deterministic.

### Prompt template

- End-mark family: `"<sentence with its final mark>" Which mark ends this sentence?\n`
  - e.g. `"Where are my keys?" Which mark ends this sentence?\n` → `question mark`
- Capitalization family: `"<sentence with the target word lowercased>" Does the word '<target>' need a capital letter?\n`
  - e.g. `"I went to nairobi yesterday." Does the word 'nairobi' need a capital letter?\n` → `capital`
  - e.g. `"I fed the dog." Does the word 'dog' need a capital letter?\n` → `small`

### Deterministic answer rule

- End-mark: read the final glyph of the sentence — `?` → `question mark`; `!` →
  `exclamation mark`; `.` → `period`. No interpretive judgement.
- Capitalization: the target word needs a capital (`capital`) **iff** it is
  (a) the first word of the sentence, **or** (b) the pronoun `I`, **or** (c) a
  member of the fixed proper-noun pool (people/places). Otherwise `small`.
  The proper-noun pool is closed and declared at build time, so the rule is
  mechanical and reproducible.

### Label set

- End-mark: `{period, question mark, exclamation mark}`
- Capitalization: `{capital, small}`

### Train/dev split strategy

- Pools: 20 declarative, 12 interrogative, 8 exclamatory and 6 imperative
  sentence frames; 40 common nouns, 12 proper nouns, 12 verbs, 12 adjectives.
- Every item is (frame × filler set × target word). TRAIN and DEV/exam share
  the full word inventory but use **disjoint combinations**: a given frame +
  filler + target triple appears in exactly one split. All frames and all words
  appear in TRAIN; the exam recombines them.
- Excluded from this lesson: "choose the correct end mark" with the mark
  removed, because imperative sentences may end in either `.` or `!` and would
  make labels non-deterministic. That is deferred to Spec 3, where the label is
  fixed by template family.

### Expected exam size

400 held-out items: 200 end-mark (period/question/exclamation ~balanced) and
200 capitalization (100 capital / 100 small, split across first-word, `I`,
proper-noun and common-noun cases).

### Justification

KICD G1–G3 lists punctuation and guided sentence mechanics; the secondary
outline lists punctuation/mechanics. Identification with fixed labels and a
mechanical rule is feasible for this small student, whereas open-ended
"punctuate this paragraph" is not deterministic. The exercise format mirrors
the PDFs' "circle/underline/rewrite with capitals" drills in shape only, with
all content newly authored.

---

## Spec 2 — `a` / `an` / `the` selection

### Prompt template

`<sentence with one blank> Choose a, an or the for the blank.\n`
- `"I have ___ apple." Choose a, an or the for the blank.\n` → `an`
- `"This is ___ best apple I know." Choose a, an or the for the blank.\n` → `the`

### Deterministic answer rule

Applied in order to each fixed template:

1. If the template contains an explicit specificity cue — `best`/`biggest`/
   `first`/`only`/`same`, or a prior mention of the same noun in the same item
   ("I saw a X. Then ___ X …") — the answer is `the`.
2. Otherwise, let **N** be the head noun of the noun phrase following the blank
   (skipping any adjective). If the first letter of N is `a, e, i, o, u`, the
   answer is `an`.
3. Otherwise the answer is `a`.

The noun pool is tagged with its initial-letter class and contains **no**
sound exceptions (`hour`, `honest`, `university`, `one`, …) and no mass/plural
nouns, so rules 1–3 are total and unambiguous.

### Label set

`{a, an, the}`

### Train/dev split strategy

- Pool: 60 singular countable nouns (24 vowel-initial, 36 consonant-initial)
  and 8 fixed templates (3 indefinite with the head noun directly after the
  blank, 2 indefinite with an intervening adjective, 3 definite via cue or
  prior mention); small fixed adjective pool for the intervening-adjective
  templates.
- TRAIN and exam use the same nouns and templates but **disjoint
  (template × noun × adjective) triples**. A noun never seen with a given
  template in TRAIN is a valid exam item; a never-seen noun is not.
- Label balance is enforced at build time by stratifying on the three labels.

### Expected exam size

400 held-out items (aim ~150 `a`, ~150 `an`, ~100 `the`), all seen words, new
pairings.

### Justification

Articles are explicit in the KICD outline (secondary Forms 1–4 "articles"; G5
determiners) and were ranked as feasible because the option set is fixed. The
gap-fill "write the correct article in each blank" format is inspired by the
PDFs; every sentence and noun here is original. Uncountable nouns and sound
exceptions are deliberately excluded to keep labels deterministic.

---

## Spec 3 — Sentence-type identification

### Prompt template

`<sentence> What kind of sentence is this?\n`
- `"The dog chased the boy." What kind of sentence is this?\n` → `declarative`
- `"Where are my keys?" What kind of sentence is this?\n` → `interrogative`
- `"Open the door." What kind of sentence is this?\n` → `imperative`
- `"What a big dog!" What kind of sentence is this?\n` → `exclamatory`

### Deterministic answer rule

Decision procedure (first match wins) over generator-labeled template families:

1. Sentence ends with `?` → `interrogative`.
2. Sentence matches an imperative pattern — begins with a base-form verb,
   `Please …`, or `Don't …`, with **no explicit subject** — → `imperative`
   (regardless of whether it ends in `.` or `!`).
3. Sentence ends with `!` → `exclamatory`.
4. Otherwise → `declarative`.

Template families are generated with these properties, so the procedure is
total: declarative families always end in `.` and have an explicit subject;
interrogative families always end in `?`; exclamatory families (`What a …!`,
`How …!`, `… is so …!`) end in `!` and always have a subject; imperative
families have no subject and are tested before the `!` rule. Ambiguous cases
(e.g. subjectless `Go to your room!`) are assigned by rule 2, never left to
interpretation.

### Label set

`{declarative, interrogative, imperative, exclamatory}`

### Train/dev split strategy

- Pool: 24 template families (6 per type) with slots for nouns, verbs,
  adjectives and places drawn from a fixed known vocabulary (~60 words).
- TRAIN and exam share all 24 families and all words, but use disjoint
  (family × filler) combinations; each generated sentence appears in one split.
- Exam is stratified to 100 items per label so no single surface mark (e.g.
  `?`) can solve the whole exam.

### Expected exam size

400 held-out items (100 per sentence type), seen vocabulary, unseen
combinations.

### Justification

Interrogatives and sentence-type transformations are named at G7–G9 and
sentence types at secondary Forms 1–4 in `REPORT.md`. The four labels are fixed
and the PDFs' identification exercises provide the exercise shape ("tell what
kind of sentence"); all example sentences are authored here. Keeping
imperative-before-exclamation in the rule removes the main source of label
ambiguity.

---

## Spec 4 — Active/passive voice identification (with transformation extension)

Primary exam = identification. A transformation variant is fully specified as
an optional follow-up lesson with its own preregistration.

### Prompt template

- Identification: `"<sentence> Is this sentence active or passive?\n"`
  - `"The dog chased the boy." Is this sentence active or passive?\n` → `active`
  - `"The boy was chased by the dog." Is this sentence active or passive?\n` → `passive`
- Transformation (extension): `"<active sentence> Change to passive.\n"`
  - `"The dog chased the boy. Change to passive.\n" → "The boy was chased by the dog."`

### Deterministic answer rule

- Identification: passive iff the item was generated from the passive family
  (surface form `<Patient> was/were <past-participle> by <Agent>`); otherwise
  active. The label is carried by the template family and verified against
  that surface signature, so it is mechanical.
- Transformation (extension): swap Agent and Patient; replace the simple-past
  verb with `was`/`were` + past participle; append `by <Agent>`. Auxiliary
  agreement: new subject singular → `was`, plural → `were`. Only **regular**
  verbs are used, so past participle = the simple-past `-ed` form. Exact string
  output, compared by exact match.

### Label set

- Identification: `{active, passive}`
- Transformation: the target passive sentence string (exact match)

### Train/dev split strategy

- Pool: 40 nouns (20 singular, 20 plural) and 16 regular verbs; 6 active
  templates (`<Agent> <verb-ed> <Patient>.`) and 6 passive templates
  (`<Patient> was/were <verb-ed> by <Agent>.`).
- TRAIN and exam use the same nouns and verbs but **disjoint
  (agent, patient, verb, voice-template) tuples**. Every word is seen in TRAIN;
  the exam recombines agents, patients and verbs.
- Exam stratified 200 active / 200 passive. The transformation extension uses
  the same disjointness rule on triples and never reuses exam sentences from
  the identification exam.

### Expected exam size

Identification: 400 held-out items (200 per label).
Transformation extension: 400 held-out items (own exam, own preregistration).

### Justification

Active/passive voice is specified for G7–G9 and secondary Forms 1–4 in
`REPORT.md` and was ranked as a feasible fixed-label skill. Identification is
the deterministic core; the transformation extension is included because the
student already has an accepted simple-past transformation operator to build
on. Irregular verbs, other tenses and agentless passives are excluded so both
rules stay total; the "change to passive" instruction format mirrors the
PDFs' transformation drills in shape only, with original sentences.

---

## Integration notes

- Ordering suggestion: Spec 3 (sentence types) and Spec 1 (punctuation) share
  frame pools and are cheapest first; Spec 2 (articles) and Spec 4 (voice)
  follow once the student reliably holds fixed-label selections. This is a
  development ordering, not a claim of KICD graduation.
- Each spec needs its own lesson ID on the curriculum map, an owner decision
  and a preregistration before data is built or training starts (CURRICULUM_MAP
  "binding rule"). This document supplies only the deterministic design.
- No KICD or copyrighted PDF text is reproduced here; the PDFs in
  `C:/Users/orcha/AppData/Local/Temp/opencode/mentra-research` were read only to
  observe exercise formats (gap-fill, circle/underline, rewrite, label-by-type).
