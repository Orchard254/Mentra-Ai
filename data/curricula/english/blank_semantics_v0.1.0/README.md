# E-BLANK-001: Missing-span semantics — TRAIN-only candidate dataset

The accepted Mentra V2 student has **not demonstrated** that it understands `___` represents a missing-text position. In the previous ARTICLES-001 baseline, six TRAIN-practice prompts produced blank/EOS outputs; grammar misunderstanding was **not** thereby proven. This independent dataset teaches the *task operation before the subject*. It does not modify the model, tokenizer, accepted weights, previous canonical source documents or Sol's Colab work.

## Graded progression

| Tier | Samples | Intended prerequisite | Training contract |
|---|---:|---|---|
| B0 | 12 | None | Produce short requested text, no blank |
| B1 | 18 | Demonstrated B0 | Insert **given** text into a single marker and output **complete sentence** |
| B2 | 24 | Demonstrated B1 | 12 matched sentence pairs contrasting **missing text only** vs **completed sentence** output |
| B3 | 18 | Demonstrated B2 and basic context reading | Select replacement from two options using explicit context; output **missing text only** |

B1 has 6 each of beginning/middle/end; B2 has 8 of each position (across output-mode pairs); B3 has 6 of each. B3 choice answers are balanced 9 first/9 second, and each answer appears in its context. Replacement spans include single and multiple words. **All 60 blank-task examples contain exactly one instance of `___` in `input_text`; `expected_completed_text` is verified by exact substitution, and `answer` is verified against `output_mode`.**

## Format and safeguards

File: `train_practice.jsonl`. Each record includes `tier`, `task_type`, `input_text`, `replacement_text`, `blank_marker`, `slot_position`, `output_mode`, `expected_completed_text`, `prompt`, `answer`, `choices`, `context`, `teacher_explanation`, and an explicit `approved_for_training:false` gate.

These are **original examples**, NOT model-generated errors. Teacher explanations are metadata and must not be trained as the correct student answer. **Not compatible directly with existing native `mentra.data.documents` format**; Sol must implement/review an explicit masked answer-target training adapter and mark the selected, reviewed training examples. Never fit the frozen tokenizer again. Require real GPU/CPU weight updates; teacher-side fill reconstruction can validate outputs but cannot be used to replace inference.

No DEV or examination records are included. The 32 previously public ARTICLES-001 exam prompts and 60 previous original format-drill prompts were checked for exact equality; none reused. That is a **lexical screen only**, not proof of leak-free generalization. Create a **fresh independently protected, never-seen** examination elsewhere with varied positions, novel substitutions, new wording, output-mode pairs and held-out template families. Do not put sealed final questions in this PR or use public exam failures for correction.

B3 tests context extraction **in addition to** blank semantics; inability on B3 with successful B1/B2 is not proof of blank misunderstanding. Preregister threshold/subset and retain 15% rehearsal, accepted checkpoint/rollback protections. Never claim graduate mastery from reading this dataset, teacher-supplied reconstruction or decreasing token loss alone.

This is original Mentra curriculum preparation. KICD publication content is not copied or certified. Human teacher review is pending.
Related GitHub: Sol experiment issue #167 and GPU implementation PR #171.
