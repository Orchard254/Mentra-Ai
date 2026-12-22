# Evaluation subsystem

**Status:** active. Evaluation provides read-only evidence for the one V2 student and the one accepted curriculum lineage.

## Responsibility

- Measure next-token and lesson-specific DEVELOPMENT performance.
- Evaluate newly taught skills using source-disjoint transfer probes.
- Measure retention of every previously accepted skill.
- Preserve unedited student output and checkpoint/data hashes.
- Keep SEALED diagnostics separate from training, development selection and candidate qualification.

## Canonical implementation

- \`language.py\` owns native model metrics and candidate development evaluation.
- \`metrics.py\` owns shared metric calculations.
- \`diagnosis.py\` classifies failed learning, generalization and retention outcomes.
- \`academy.py\` supplies read-only, authored probe assessment helpers used by the teacher-guided interface. It does not train, select a competing model or promote a checkpoint.

The shared candidate review in \`training/continuation.py\` and \`curriculum/planner.py\` is the only production acceptance path. Loss reduction alone is not evidence of transfer or retention mastery.

## Evaluation boundaries

- TRAIN is for fitting.
- DEVELOPMENT is used for candidate progress and the declared development gate.
- Independent transfer/retention probes qualify generalization and preservation of previous skills.
- SEALED is opened only after a candidate is frozen, for diagnostic evaluation. It never enters training or optimizer selection.

Do not introduce separate per-domain trainers, a control-arm student, or a second candidate-selection pathway.
