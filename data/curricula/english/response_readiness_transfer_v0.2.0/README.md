# Mentra Academy — Response Readiness & Transfer TRAIN Practice Bank v0.2.0

Original Mentor/teacher-side **48 TRAIN-only candidate examples** for response readiness. Separate from the 6 observed baseline failures and 12 original drills in PR #168. The existing source PR is **NOT modified**. This collection is a **practice annotation bank**, *not* a native `mentra.data.documents` text corpus, sealed examination, evidence of learning or a trained student.

## Why this exists

The first ARTICLES-001 experiment (#164) failed at response formation: the **accepted student** returned EOS / an empty decoded continuation on the six observed TRAIN-practice items. The **rejected candidate** repeated partial lesson headings. Therefore the immediate question is whether the existing student can learn to produce short task-conditioned answers, before claims about grammatical generalization.

## Tiered curricular intent (not school grades)

- **R0: 18 examples**. Copy a word/short phrase, select the requested printed token, identify the first/last letter, return the answer after an explicit `Answer:` label. This is formatting / basic written-symbol competence, *not evidence that Mentra has completed F1/K0*. Don't advance merely on training accuracy.
- **R1: 18 examples**. Recover person, place, object or time from short written context; simple yes/no negatives, speaker response. Only release after R0 is demonstrated through TRAIN diagnostics and fresh validation, not based on grade labels.
- **R2: 12 examples**. Apply a change, reverse short order, compare, sequence and use an explicit textual reason; release after R1 is demonstrated. These are **foundation exercise candidates, not native KICD school grades and not proof of formal sentence/grammar understanding**.

Each JSONL record includes `prompt`, `answer`, `supervision_target`, `explanation`, proposed `prerequisite`, and an explicit `approved_for_neural_training:false` until independent teaching/experiment review. An experimental masked-target objective may use the correct answer as target after approval; the natural-language explanation is **teacher metadata, not an automatically correct generated student response or ground-truth semantic rule**.

### Source integrity and exclusion

Author-side checked these candidate prompts against:
- 216 canonical Academy documents in merged PR #160;
- 40 draft documents in #161; 16 draft documents in #165;
- 12 earlier author-created format examples from PR #168;
- all 32 public ARTICLES-001 examination prompts in #164.

**Results:** 48 unique new prompts; no exact prior practice duplicate; no public examination prompt reused; no identical full prompt contained in the existing Academy document texts; no shared 12-word sequences with the Academy document set. The latter is a lexical screen, **not proof of semantic independence or sealed holdout**.

### Important scientific controls

The data bank should NOT be appended to `academy_native_v05/documents.jsonl` or mixed as untargeted next-token text. Do not treat original author-created drills as observed model errors. Do not mix any DEV/exam answers in training. Sol must choose exact train IDs per arm **before running a new held-out test**; teacher review pending. No learning/checkpoint promotion or tokenizer changes are performed here. Rehearsal budget, accepted parent SHA and original backup remain protected.

User requested original educational curriculum data preparation, with KICD used only as broad level reference; nothing from KICD designs/textbooks was reproduced. This bank avoids teaching `a/an` choices or touching the historical article test prompts. The task includes short-answer response formats, not spoken/audio competency.
