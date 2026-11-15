# Attempt-first dataset integration — v0.2.0

## Canonical entry point
Use `manifest.json` as the inventory of all exercise banks, rather than globbing arbitrary historical English corpus files or using the retired top-level `datasets/` directory. Read `lessons.jsonl` for the canonical 53 competencies and prerequisite sequence.

TRAIN = `train_guided.jsonl`, `train_independent.jsonl`, plus all three `additional_train_banks`. Total **1410** exercises. Public development = the original unanswered development file plus three keyed diagnostic banks. Total **491**, *not training examples*. Test all 53 skill IDs with per-skill metrics.

## Attempt-first sequence
1. Render `student_first_attempt.prompt` for the model. Never render `teacher_only` during the first attempt.
2. Record the raw neural prediction and score it with an appropriately verified evaluator.
3. Only then expose graded hints, teacher feedback, and worked examples as configured in the lesson card.
4. Perform actual neural updates using only eligible TRAIN records. Do not mistake showing worked examples for updating weights.
5. Assess on *public* development separately; repeat/compare cautiously because its items and many keys are visible.
6. For official advancement, require independent protected exams, retention checks and immutable checkpoint lineage. No P3 writing graduation by exact-string match.

Every record includes `id`, `lesson_id`, `stage`, `role`, `split`, `student_first_attempt` and, for scored examples, `teacher_only.expected_answer`. Experimental augmentations also include `family` and `provenance`. Existing original records have separate provenance fields; adapt them without mutating original evidence.

## Status limitations
The content is structurally complete for an **engineering pilot**, not an approved complete Kenyan curriculum. All individual training flags remain false, so the engine must not silently lift them. A consciously marked experiment may evaluate technical mechanisms using separate synthetic fixtures. Substantive Academy training should await editorial and source-license review.

KICD source references provide curriculum ideas only; they are not permissions to reproduce official copyrighted content. School-grade assignments PP1–G3 are provisional, and some early language examples with formal grammar terminology require releveling or revision.

Exact prompt deduplication and source hashes have been checked; semantic and generator-family independence have not been proven. The public diagnostics reuse related templates and cannot substitute for sealed independent confirmation.

## Next scientific tasks
- Run attempt-first vs teach-first and ordinary-supervised-learning baselines with matched initialization, supervised labels, steps/tokens and hardware costs.
- Evaluate per-skill acquisition, unseen operand combinations and novel instruction formats, then retention across sequential lessons.
- Report both successes and negative results without declaring theory proven from an engineering smoke test.
- Add independently reviewed protected assessments outside Git, and keep them out of teacher prompts, replay and adaptive tuning.

The 19-pass `qa_report.json` is a structural report, not a Python training result.
