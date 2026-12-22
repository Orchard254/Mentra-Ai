# Curriculum subsystem

**Status:** active. This is the single source of truth for the accepted V2 student lineage.

## Responsibility

- Maintain the ordered lesson progression: letters → sentences → stories → paragraphs → reasoning → metacognition.
- Verify each new lesson's parent checkpoint, tokenizer identity, data receipts and declared training protocol.
- Record candidate acceptance or rejection with a content-hash-verified decision record.
- Preserve the last accepted checkpoint when a candidate fails.

## Canonical implementation

\`planner.py\` owns the one accepted ledger and is tested by \`tests/unit/test_curriculum.py\`.

\`continue_lesson\` in the shared training subsystem creates a child candidate from the accepted parent. \`review_candidate\` is the only promotion boundary. A candidate needs the declared DEVELOPMENT improvement and previous-skill retention gates plus independent, hash-bound transfer and retention qualification. A diagnostic or sealed test score cannot substitute for qualification.

The one accepted pointer is authoritative. Failed candidates remain available as immutable evidence, but they are not alternate students, replacement roots or fallback workflows.

## Locked stage order

1. Letters
2. Sentences
3. Stories
4. Paragraphs
5. Reasoning — one six-phase structured reasoning curriculum.
6. Metacognition — QUEST follows reasoning, on the same student and lineage.

The 40 reasoning subject domains are content coverage within stage 5, not independent training pipelines.

## Operating rules

- Never initialize a second production root because a lesson failed.
- Never change the frozen tokenizer, parameterization or acceptance policy silently.
- Never read SEALED examples during training or use them to tune a candidate.
- Recover an interrupted lesson with its exact saved run state; do not restart or replace it.
- Diagnose and repair a failed candidate within the same architecture before proceeding.

Agents: follow \`AGENTS.md\`, \`docs/product/LEARNING_CONTRACT.md\` and \`docs/architecture/MODULES.md\`.
