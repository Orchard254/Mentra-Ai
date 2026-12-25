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
The canonical specification v3.0 and operational template v2.5 remain authoritative.
Review each item on evidence, not the presence of a heading, checklist tick,
teacher-text match or loss decrease. Score the six existing phase keys as booleans;
provide concrete evidence for every judgment and identify the primary failed
phase when any phase fails. For v2.5, review the five task-specific handoffs: each next phase must actually use the preceding result or limitation. A generic transition is not a pass.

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

## Paired reasoning challenges (development diagnostics)

`mentra v2 reasoning-challenge` adds **read-only development assessments**, not a
new learning stage, trainer, SEALED exam, or alternate acceptance gate. It
generates private reproducible bundles from a fresh random seed. The default is
six related groups (two each in arithmetic, strict ordering and local rule-chain
composition), with seven prompts per group:

| Role | Test |
|---|---|
| base | Solve the given task. |
| changed | Change a decisive premise; the correct answer must change. |
| irrelevant | Add an unrelated detail; the correct answer must remain unchanged. |
| transfer | Compose the operation on a new value/context or a longer chain. |
| missing | Remove a required input; the verifier expects unknown. |
| verify_correct | Independently check a correct proposal and retain the result. |
| verify_wrong | Independently check an incorrect proposal, reject it and correct the result. |

An executable oracle operates on structured **task facts**, not the model's
assertions. Native generation sees only the task prompt, never the expected
answer; verification prompts deliberately include the student proposal. For
objective grading, request a whole answer or `correct: RESULT` /
`incorrect: RESULT`. This is intentionally a narrow response contract; report
parse rate separately, and do not infer semantic wrongness from an off-format
but potentially correct explanation. Incomplete output, rejected six-phase
structure, or exhausted context get no credit. Pairs count only when both
required responses are correct; all seven must pass for a full group pass.
A 42-item run has six paired groups, **not 42 independent families**. Template
families are public; actual private seeds/instances are local. This demonstrates
behavior on controlled synthetic tasks, not general reasoning mastery.

### Local or Colab procedure

1. Use a private directory outside the repository; do not upload challenge
   manifests, captures, answers, or private phase text to Git.
2. Before evaluation, freeze a new development bundle and retain the printed
   SHA-256. Freeze the candidate/evaluation policy before scoring.
3. Supply the actual checkpoint SHA-256 and the complete visible native
   TRAIN/DEVELOPMENT source files for its lineage and frozen tokenizer. Include
   any available future visible teaching corpus as well when screening overlap.
   Never supply SEALED files or roots. The audit verifies exact receipt coverage,
   text hashes, and normalized task/prompt overlap with source text and vocabulary.
   This cannot certify semantic or problem-family separation; retain the existing
   independent family review and separate sealed workflow.
4. Use the same pinned bundle, token cap, device, PyTorch version and tokenizer for
   baseline and candidate. Effective token budgets may differ with context size;
   the comparison reports that difference. Private capture preserves unedited
   generation, EOS, budget and format status. Only scores/statuses leave the
   private capture path; accepted checkpoints and optimizer state are unchanged.
5. Compare paired improvements and regressions; report the number of groups per
   metric and individual answer/parse/verdict accuracy. A correct answer and a
   correct verification verdict are independently scored. No automatic training or
   acceptance actions follow from these descriptive diagnostics.

Example commands (replace each SHA placeholder with the actual 64-character hash;
repeat `--source` for all disjoint visible native files):

```bash
mentra v2 reasoning-challenge prepare --output private/challenge.json --groups-per-domain 2
mentra v2 reasoning-challenge capture --checkpoint baseline.pt --checkpoint-sha256 BASE_SHA \
  --manifest private/challenge.json --manifest-sha256 MANIFEST_SHA \
  --source visible-lineage.jsonl --output private/baseline.json --max-new-tokens 2048 --device cpu
mentra v2 reasoning-challenge capture --checkpoint candidate.pt --checkpoint-sha256 CANDIDATE_SHA \
  --manifest private/challenge.json --manifest-sha256 MANIFEST_SHA \
  --source visible-candidate-lineage.jsonl --output private/candidate.json --max-new-tokens 2048 --device cpu
mentra v2 reasoning-challenge compare --manifest private/challenge.json --manifest-sha256 MANIFEST_SHA \
  --baseline private/baseline.json --baseline-sha256 BASE_CAPTURE_SHA \
  --candidate private/candidate.json --candidate-sha256 CANDIDATE_CAPTURE_SHA \
  --output private/comparison.json
```

Because observable behavior does not establish phase faithfulness, use
`review-handoffs` for **human** inspection of reasoning-exposed private captures.
Provide JSON with `reviewed_by`, the exact `capture_sha256`, and one `items`
entry per capture ID. Each entry has `id`, `passed` (five boolean keys) and
`evidence` (same keys, non-empty task-specific explanations). The five keys
are `task_to_knowledge`, `knowledge_to_reasoning`, `reasoning_to_comparison`,
`comparison_to_validation`, `validation_to_final`. On an invalid/incomplete
trajectory, record all five false with evidence of the failure; do not infer a
pass from partial text. For a correction, inspect detection, corrected
computation and revalidation. This produces handoff and all-five rates, not an
automatic semantic verdict or a new qualification gate.

```bash
mentra v2 reasoning-challenge review-handoffs --manifest private/challenge.json \
  --manifest-sha256 MANIFEST_SHA --capture private/candidate.json \
  --capture-sha256 CANDIDATE_CAPTURE_SHA --judgments private/judgments.json \
  --output private/handoff-review.json
PYTHONPATH=src python -m unittest discover -s tests/unit -p test_reasoning_challenges.py -v
```

Keep development diagnostics distinct from final sealed examination. Never use
individual test answers to create training rows. If weaknesses motivate a new
lesson, author independently reviewed examples from distinct problem families.
