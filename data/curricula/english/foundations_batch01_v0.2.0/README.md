# Mentra V2 · Foundational English Inventory + Original Lesson Batch 01

**Status:** Editorial pilot, 2026-11-15. Original content drafted for review, **not** a mastered-skill claim, finalized textbook, KICD publication or full language-model training corpus.

This batch extends (does not overwrite) the existing 72-document English pilot in PR #153. The original introductory SVO and word-class lessons are still valuable. This batch adds explicit everyday dialogues, capitalized names, polite requests, space relations, article exceptions, commands, plurals, paragraph editing and further independent examples.

## Dataset components

- `curriculum/foundational_inventory.jsonl`: 52 independently authored competency ideas spanning PP1, PP2 and Grades 1–3. This is **proposed Mentra Academy mapping**, not official KICD coding.
- `train/lesson_documents.jsonl`: 15 original fully written explanation/example/reading/answer lessons. These texts are **actual language-model training source records**.
- `train/worked_exercises.jsonl`: 45 indexed worked answers also already present in the lesson documents; **do not double-count** as separate LM training documents unless explicitly sampling for a guided-practice objective.
- `dev/development_documents.jsonl`: 5 independently authored development passages across the five levels. Do not put these into the tokenizer fit or training dataset.
- `dev/development_questions.jsonl`: 10 public development questions/answers, **not sealed graduation exams**.
- `manifest.json` and `QUALITY_REPORT.md`: source provenance and automatic checks.

## Neural teacher and graduation boundary

A rule such as **Subject + Verb + Object** is a legitimate subject for written teaching. The model should learn from explanation, examples, guided practice and real reading through **weight updates**, not from a Python parser that already knows an answer. The Academy's controller can use the `skill_id` for lesson planning and scoring; this label must not be misreported as a representation the neural network discovered.

The owner requested mastery-based graduation: graduation requires independently held-out, unseen variation and retention checks, but **do not publish sealed exam answer keys** in the training repository. These public DEV records are ordinary diagnostics only. Build sealed exams in a controlled private assessment store when Sol has an appropriate secure pipeline.

## Loading

1. Read canonical records from `train/lesson_documents.jsonl` for next-token learning, using the `text` field. Keep document boundaries and record IDs.
2. Fit byte-BPE on TRAIN text only. Never include DEV or future sealed exams during tokenizer fitting.
3. Use `dev/development_documents.jsonl` for development loss/qualitative checks and `dev/development_questions.jsonl` as optional public debugging diagnostics.
4. Some exercise answers admit multiple valid phrasings. Evaluate equivalence carefully; do not treat exact match as perfect grammatical judgment.
5. Do not silently join this content with the existing pilot without source-family and near-duplicate auditing.

## Pending

Independent grammar/editorial review, human-cultural review, KICD level alignment review, longer stories, truly independent sealed exams, and more diverse source texts. This is a small batch for pipeline development, not enough to pretrain the canonical ~12M-parameter model well.
