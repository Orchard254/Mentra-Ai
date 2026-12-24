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

## Reasoning competence diagnostics

Use the existing private native capture and review workflow in `reasoning.py`.
The canonical specification v2.9 and operational template v2.4 remain authoritative.
Review each item on evidence, not the presence of a heading, checklist tick,
teacher-text match or loss decrease. Score the six existing phase keys as booleans;
provide concrete evidence for every judgment and identify the primary failed
phase when any phase fails.

| Phase (canonical meaning) | What to verify |
|---|---|
| Task analysis | Main goal, objectives, constraints, language, premise, applicable risk/trap. |
| Knowledge check | Required inputs and facts distinguished from assumptions and unknowns; no invented evidence. |
| Step-by-step reasoning | Traceable, logically valid processing of each objective using the stated evidence; independent recomputation where possible. |
| Comparative analysis | Relevant alternatives and criteria, or a supported reason comparison is unnecessary. |
| Validation | Actual objectives and corresponding steps/results checked; numbers, constraints, uncertainty and applicable correction verified. An unsupported pass claim is not success. |
| Final output | Correct, relevant, appropriately scoped answer; no uncorrected false premise, invented fact or forbidden internal trace. |

For a deliberate loop-back, assess chronological detection and correction, not
merely the corrected last answer. A first-pass mistake caught and genuinely
corrected is not automatically a final competence failure. Preserve unedited
native captures and keep review evidence private. If semantic evidence is
ambiguous, complete independent review before submitting a pass/fail judgment;
the report is not an automatic factual or semantic judge.

`summarize_review` retains existing format accuracy, per-phase accuracy, primary
failure counts and the severe false-validation count (claimed pass with incorrect
final answer). It also reports:

- `joint_accuracy.all_phases`: fraction of items passing all six phase judgments.
- `joint_accuracy.format_and_all_phases`: fraction passing both structural format
  and all six phase judgments; both joint rates are also broken down by language
  and stress category with item counts.
- Counts of correct final answers with failed internal phases, format passes
  with failed competence, and claimed validation passes where Phase 5 failed.
  These categories can overlap; they are not an additive partition.

`compare_reviews` compares the same probe digest, item IDs, split, format policy
and category assignments. For each metric, paired transition counts distinguish
retained passes, improvements, regressions and retained failures. A zero net
gain can conceal equal improvements and regressions; inspect the paired counts.
These are descriptive diagnostics, not new qualification thresholds. The existing
scaffold/full/targeted acceptance rules and separate transfer/retention gate
remain in force.

Loss reports preserve per-phase initial/latest/change where recorded
deterministic sample receipts match across history. Positive loss change means
worse next-token fit, not proven reasoning failure. Missing legacy receipts are
marked unverified, not treated as matching evidence. A changed source hash,
sampled row/token count or scope is invalid evaluation evidence; the learning
controller stops and does not update its best-checkpoint pointer from that
comparison. No new optimizer settings, model architecture or curriculum stages.

The learning controller separates the absolute best development loss (used for
checkpoint selection) from the persisted patience reference. Individually small
decreases accumulate against that reference; they reset patience once cumulative
improvement exceeds the configured minimum delta. A learning-rate reduction
restarts patience from the absolute best loss. Neither operation changes the
qualification requirements. Recover an interrupted run with its original engine
revision, as the new controller changes the exact recovery fingerprint.

Focused dependency-free checks (no training):

```bash
PYTHONPATH=src python -m unittest discover -s tests/unit -p test_reasoning_diagnostics.py -v
PYTHONPATH=src python -m unittest discover -s tests/unit -p test_controller_receipts.py -v
```

Full project tests still require the repository's declared PyTorch and pytest
dependencies.
