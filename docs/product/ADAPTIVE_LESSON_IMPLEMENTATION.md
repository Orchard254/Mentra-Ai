# Adaptive V2 lesson implementation status

**Date:** 2026-11-16  
**Status:** implementation complete for the Curriculum–Teacher–Student Contract; no training or promotion has been run as part of this work.

This document records where the contract's responsibilities now live. It supplements, and does not replace, the [authoritative learning contract](LEARNING_CONTRACT.md), the [Teacher Contract](TEACHER_CONTRACT.md) and the architecture registry. Subsystem README files under `src/mentra` remain at their accepted preservation baseline; current status is described here and in the ADRs.

## Responsibility map

| Contract responsibility | Implementation | Boundary |
|---|---|---|
| Curriculum framework | `teachers.contracts.CurriculumContext` / `ConceptObjective` plus `curriculum.planner` ledger | `interfaces.lesson_config` constructs the full prerequisite graph and mastery criteria from the authoritative lesson configuration. It never reads sealed assessment data and cannot be changed by the teacher. |
| Teacher engine | `teachers.adapter.RuleBasedTeacher`, `AssociationFirstTeacher`, `TeacherDecisionEngine` | Two deterministic strategies demonstrate that one curriculum can be taught differently; provider-neutral proposals are validated and the teacher recommends but never certifies mastery. |
| Learner profile | `teachers.contracts.LearnerProfile` / `ConceptEvidence` | States require recorded attempts, independent passes, transfer passes and retention passes; exposure alone cannot promote a state. |
| Student model | `interfaces.adaptive.NativeV2Student` | Generates unedited answers from the exact accepted/candidate checkpoint resolved by SHA-256; no teacher call at inference. |
| Training engine | `training.teacher_updates.NativeTeacherMicroTrainer` | Applies only curriculum-verified target references to the continuing native V2 student with optimizer continuity and the declared 15% rehearsal policy. |
| Evaluation engine | `interfaces.adaptive.CurriculumAnswerKeyEvaluator` for TRAIN grading; `evaluation.academy` sealed probe scoring for transfer/retention | TRAIN answer keys cannot certify transfer, retention or mastery. |
| Progression controller | `interfaces.adaptive.CurriculumProgressionVerifier` with `interfaces.probes.NativeProbeAssessor` | Requires independent evidence bound to the exact candidate checkpoint, with separate transfer and parent-relative retention gates. |
| CLI/config entry point | `mentra v2 adaptive-lesson --config <file>` via `interfaces.lesson_config` | Loads the authoritative curriculum/learner config, verifies probe catalog hashes and checkpoint lineage, composes all native ports and writes answer-free session evidence. |
| Session evidence | `orchestration.sessions` | Append-only, hash-chained, answer-free session records; no raw student answer or training target is persisted. |

## What the native runner now does

1. The teacher selects an instructional action from the active curriculum objective and evaluated learner evidence.
2. The authored provider presents a bounded TRAIN task without exposing its answer key.
3. The native student answers from the resolved checkpoint; only the evaluator receives the raw answer.
4. Correct, answer-key-verified items become pending `VerifiedTeachingTarget` references. Student mistakes remain diagnostic only.
5. A validated micro-update request is executed by the native trainer, producing a distinct unaccepted candidate checkpoint with real weight change and optimizer-step evidence.
6. An `ADVANCE` recommendation is accepted by the runner only after the independent assessor scores sealed transfer probes and parent-relative retention probes against the same candidate checkpoint and the curriculum's mastery status passes.
7. Session results can be appended to a tamper-evident JSONL record through `append_session_record`.
8. The `adaptive-lesson` CLI runs the same composition from a strict JSON config. With an explicit `initial_checkpoint_sha256`/`initial_weights_sha256` pair it opens an existing immutable candidate in review mode and assesses it without applying another update.

## Explicit boundaries

- No training run, checkpoint promotion or acceptance decision was executed to produce this implementation.
- No external teacher LLM, network service, paid API or generated lesson content is used. A provider-neutral adapter protocol exists, but connecting a paid/external lesson provider requires explicit owner approval; it is not a prerequisite for native V2 training.
- No accepted checkpoint, tokenizer, model architecture, optimizer or sealed examination was modified.
- The local reference policy does not weaken objectives or mastery criteria; validation rejects out-of-scope targets, skipped prerequisites, unproven associations and unverified advancement.
- Probe catalogs must be hash-pinned, sealed, concept-scoped and disjoint from TRAIN/development families and the fitted tokenizer vocabulary.
- Passing the coordinator and its tests is engineering evidence only; it is not evidence that the neural student learned a skill.

## Verification

`tests/integration/test_adaptive_lesson_cli.py` trains a disposable V2 parent checkpoint from authorized authored documents, registers a local acceptance ledger, applies a real teacher-directed micro-update to produce an immutable candidate, then runs the CLI against hash-pinned sealed transfer/retention catalogs. The real student fails those unseen gates, so the session fails closed with checkpoint-bound evidence and a durable session record. The pass path remains covered by deterministically scored unit tests; no sealed answer is used as teaching data.

Local verification commands used for this work:

```bash
python -m pytest -q tests/unit/test_teachers.py tests/unit/test_adaptive_interfaces.py tests/unit/test_probe_assessment.py tests/unit/test_orchestration.py
python -m pytest -q tests/integration/test_adaptive_lesson_cli.py
python -m pytest -q tests/architecture
python -m pytest -q
```

GitHub Actions credits are exhausted; no hosted CI pass is claimed.
