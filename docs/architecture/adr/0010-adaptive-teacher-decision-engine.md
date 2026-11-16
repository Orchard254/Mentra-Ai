# ADR 0010 — Adaptive teacher decision engine

**Status:** accepted by owner agreement, 2026-11-16  
**Scope:** Mentra V2 instructional control; no neural architecture change

## Context

The Mentra curriculum defines prerequisite-ordered learning objectives and mastery requirements. The owner confirmed that the curriculum must guide both teacher and student, while the teacher is responsible for how the student learns.

The \`teachers\` subsystem was reserved. The project needs a testable decision boundary that receives the active curriculum, learner evidence and latest evaluated response, then selects the next instructional action. It must preserve the existing student, accepted weights, tokenizer and evaluation boundaries.

## Decision

1. Activate the existing \`teachers\` domain using \`contracts.py\` and \`adapter.py\`; do not add a new top-level subsystem.
2. Define immutable typed contracts for curriculum objectives/prerequisites, learner concept evidence, evaluated student responses, verified target references and structured teaching decisions.
3. Provide a provider-neutral \`TeacherAdapter\` protocol. The first implementation is a deterministic local \`RuleBasedTeacher\`; no external LLM, network call or paid service is used.
4. Wrap every proposal in \`TeacherDecisionEngine\` validation. A proposal cannot change the active curriculum objective, bypass the deepest unmet prerequisite, use an unproven association, request unverified training targets, or recommend advancement before curriculum-defined mastery and prerequisite evidence exist.
5. Let the teacher choose between introduction, prerequisite teaching, guided practice, hints, alternative explanations, independent attempts, transfer/retention assessments, micro-update requests and an advance recommendation.
6. A micro-update request references only pending \`VerifiedTeachingTarget\` IDs. The initial local policy requests an update after a configurable small sequence (default three verified targets). The teacher does not execute backpropagation or directly modify weights.
7. Keep the progression/evaluation mechanism as the authority for mastery and checkpoint acceptance. The teacher's \`ADVANCE\` is a recommendation only.
8. Use familiar associations only when the learner profile contains independent evidence for them; otherwise the local policy chooses a symbolic illustration plan.

## Explicit non-goals for this milestone

- No external teacher-provider connection or paid API usage.
- No integration into the live Academy runner or actual incremental training loop.
- No changes to the Transformer, tokenizer, model configuration, optimizer or accepted checkpoint lineage.
- No teacher-generated training targets without independent verification.
- No change to curriculum objectives or mastery thresholds.

## Alternatives considered

- **A rigid curriculum script:** rejected because it cannot adapt the teaching method to observed learner difficulty.
- **Directly trust an LLM's decision or answer:** rejected because it could weaken curriculum requirements or turn unverified text into a training target.
- **Let the teacher update weights directly:** rejected because training and checkpoint safety belong to the training/artifact domains.
- **Require an external teacher service immediately:** rejected because the decision contract must be testable locally without credentials, network access or paid spending.

## Consequences

The teacher domain now has real typed contracts, a deterministic reference policy and validation tests. It can be exercised without a model or external provider. The current curriculum planner remains a V2 development acceptance ledger; orchestration must later supply the full \`CurriculumContext\` from an authoritative curriculum source.

The decision engine is not evidence that the student has learned a skill. It only decides the next instructional action. It is now integrated with the native V2 lesson loop and verified micro-update execution; provider-backed content generation and external teacher services remain future work. See [ADR 0011](0011-auditable-adaptive-lesson-orchestration.md).

Rollback is limited to reverting the teacher-domain activation and associated documentation/registry changes. The student model, tokenizer, checkpoints and historical evidence are unaffected.
