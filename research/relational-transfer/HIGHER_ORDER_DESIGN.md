# Higher-order relational transfer experiment — design (2026-11-21)

Status: **designed, not implemented**. From a read-only agent design task. Grounding
in the evidence-integrity finding that all accepted exams are held-out by
combination, not vocabulary — so generalization to unfamiliar answer words is
unproven (research direction 6, higher-order relational abstraction).

## Operation under test
Queried-role selection in an event frame: `The {A} {v-ed} the {B}.` with verbs
chased/kicked/pushed/followed/helped. Agent query `Who {v-ed} the {B}?` → `The {A}.`;
patient query `Who did the {A} {v}?` → `The {B}.` The higher-order element: the query
selects WHICH relation (agent/patient) to apply, and the same operation must work on
answer nouns never seen in TRAIN — a reusable operation, not an answer list.

## Disjointness (the critical fix)
- TRAIN_ANS = semantic_roles.NOUNS ∪ theme vocab ∪ role_generalization.EXTRA ∪
  surface WORDS ∪ greetings NAMES.
- NOVEL_ANS (~30 nouns) filtered at runtime against EVERY string in those pools and
  against all rehearsal + prior-exam text. Assert NOVEL_ANS ∩ TRAIN_ANS = ∅; no novel
  noun anywhere in TRAIN text; each novel BPE sequence ≠ any train answer sequence.
- TRAIN (~2400-3000 rows): A ∈ TRAIN_ANS as answer, B known patient, all verbs ×
  queries, new combinations; frequency-cross frequent nouns as non-answers.
- PRIMARY exam (~120): NOVEL_ANS as answer noun, known patients, new combos;
  development_ids from surviving deduped rows; assert no exam row text in TRAIN.

## Control arm (isolates memorization)
Same generator/templates/combo novelty, answer nouns from TRAIN_ANS in withheld
combinations — already 1.0 in the accepted ledger. PRIMARY(novel-vocab) vs
CONTROL(known-vocab) isolates lexical memorization. A closed-label diagnostic
(novel nouns only as passage operands; answer = frequent label "agent") localizes
abstraction vs emission. Log per-item snap-to-frequent rate and zero-shot parent
baseline on PRIMARY.

## Gates (fixed before any run)
PRIMARY novel-vocab ≥0.95; CONTROL ≥0.95; closed-label ≥0.95; all prior skills ≥0.95
each; termination 1.0 every exam; retention inside +0.40; exact 98cec6c3 lineage;
accepted student protected. Fail ⇒ ledger rejects, no promotion.

## Script
`scripts/relational_transfer_lesson.py`, pattern from uncertainty_guided_lesson.py:
refuse-overwrite; parent=accepted(LEDGER); full rehearsal (cued + cue_free + early +
greetings + roles incl patient + wc + tf + construction + paragraph + facts +
passages + verify + abstain per TRAINING_METHODOLOGY.md); plan.json + plan_sha256;
dedup; training_ids from rehearsal+train, retention_ids from parent dev receipts;
origin.parent = {sha256,weights,lesson_id,path}; LanguageOptions(seq 64, batch 8,
foundation, letters+sentences, answer_masked, allow_new_sources_frozen_tokenizer);
train(_continuation=origin); exam() all arms; record_decision(qualification);
result.json + costs. Frozen 4096 tokenizer only; no new params.

## Confound and mitigation
Byte-BPE frequent-token prior makes novel nouns snap to known words; naive
novel-answer training suppresses held-out nouns (positive-transfer result 0.248→0.019).
Mitigate/measure: frequency crossing; OPTIONAL single-byte answer encoding as a
post-process on built Windows (never edit hashed src files — preserves engine
fingerprint); log snap-to-frequent rate; zero-shot parent baseline; choose novel
nouns whose merges are not frequent train answers.

## Unknowns
Whether this small student can emit arbitrary novel byte strings from role context
with data alone; whether single-byte post-process preserves fingerprint (implementer
must confirm); CPU runtime; whether ~30 novel nouns suffice for ≥0.95.

## Status
Not implemented. Pre-registered before implementation so gates cannot move. Does not
overlap the running byte-decomposition experiment (which tests the emission mechanism
this experiment would rely on). The byte-decomposition result should inform whether the
optional single-byte encoding is needed here.
