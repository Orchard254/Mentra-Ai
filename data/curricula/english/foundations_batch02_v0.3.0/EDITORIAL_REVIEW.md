# Author-side editorial and quality review (2026-11-15)

**Reviewed by:** dataset-writing assistant using explicit per-unit checks and automated structural validation. This is **not** independent human subject-expert certification.

## Checks performed

- One completely new lesson for each of the 37 uncovered objectives in the existing PP1–Grade 3 inventory. Combined intended coverage: 52/52 lesson drafts.
- Each of the 37 lessons has five written examples, a grammar/explanation note, a contextual reading passage, three worked questions with answers and a guided independent practice prompt.
- Important boundaries explicitly taught: subject–verb–object is one common structure rather than a definition of every sentence; pronouns can be ambiguous; irregular forms exist; words such as *know* are verbs; tense shifts can be meaningful; a written word/letter distinction has one-letter words as exceptions.
- Verify unique source IDs/families, unique exact TRAIN texts, valid SHA-256 over every canonical text, 12-word train/development n-gram isolation, and no blank QA answers.
- Development texts use distinct situations and are excluded from training and tokenizer fitting.
- Training samples are substantial natural language rather than a sentence template repeated with renamed entities.

## Measured results

- TRAIN: 67 canonical documents / 9,420 word tokens / 1,618 unique word types.
- TRAIN composition: 37 lessons; 20 readings; 10 dialogues.
- Worked answer index: 111 entries already represented in lesson texts.
- DEV: 5 independently written passages and 10 public Q&A diagnostics.
- Structural failures: 0; nonblocking warnings: 0.
- Repetitive training-document pairs flagged at 7-word-shingle Jaccard ≥0.16: 0.

## Limitations / further work

- Manual third-party educator review has not been obtained; do not label the pack 'officially certified' or 'perfectly proofread.'
- This is still far too small for reliable broad-competence training of the chosen ~12M V2 model. Diverse authentic/permissioned material and additional grade-level content will be required.
- Grammar tasks may have multiple correct answers. The Academy's evaluator must handle appropriate alternatives and meaning, not blindly award scores by one exact string.
- Public DEV questions are ordinary diagnostics, **never** sealed mastery exams. Graduation exams must be maintained separately in a protected store.
- The grade levels describe proposed instructional difficulty, not precise KICD prescribed achievement ages or mandatory order for the neural model.
- The public repository records the material for integration. It does not establish any actual neural learning outcome or new F1 acceptance.
