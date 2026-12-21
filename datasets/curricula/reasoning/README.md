# Reasoning curriculum

This directory contains the single canonical Dataset 01 source. Extend the existing
`examples.jsonl` in place as additional reviewed examples are completed. Do not create
versioned copies or pre-tokenized context-window variants here.

## Current contents

- 80 complete question-and-answer trajectories from the user-provided
  `Conceptual_Reasoning_Workbook_Batch_2_Answered.docx`.
- Every record includes the original question and all six authored phases.
- All 80 records are currently marked `train`. This source alone does not provide an
  independent validation or sealed test split; do not manufacture one by randomly
  splitting examples from the same workbook.
- Phase targets are kept as complete text. Tokenization and context-window chunking
  belong in the training pipeline, not in the canonical source dataset.

## Six supervised phases

1. `intent_recognition`
2. `contextual_analysis`
3. `step_by_step_reasoning`
4. `decision_making`
5. `validation`
6. `final_answer`

These labels follow the actual answer workbook. In particular, Phase 4 is
**Decision-Making**, not Comparative Analysis. Comparisons may occur inside Phase 3
or Phase 4 where the question requires them, but must not be substituted as the phase
definition.

## Record contract

Each JSONL record contains:
- `id`, `title`, `domain`, `question`
- `phases`: all six ordered phase fields
- `source`, `split`, and `schema_version`

The training objective should supervise the six phase outputs in order and normalize
their contributions by phase. Replaying a trajectory means repeating the same ordered
supervised sequence; it is not a reinforcement-learning reward.

## Long-term context policy

Do not truncate canonical examples to match a model's current context limit. The
training pipeline must tokenize complete trajectories and preserve every target token.
Any context-limited training representation is derived at runtime from this source.
