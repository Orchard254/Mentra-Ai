# teachers subsystem

**Status:** implemented — provider-neutral decision contract and deterministic local reference policy.  
**Responsibility:** Choose adaptive instructional actions using the active curriculum and evidence of the student's demonstrated capabilities.

## Public implementation

- \`contracts.py\` defines the curriculum context, learner profile, evaluated response, verified target reference, and structured teaching decision.
- \`adapter.py\` defines the provider-neutral teacher adapter, local reference policy, and decision validator.
- \`tests/unit/test_teachers.py\` verifies prerequisite decomposition, adaptive hints/explanations, fading assistance, transfer/retention sequencing, and verified micro-update requests.

## Authority boundaries

The curriculum owns objectives, prerequisites and mastery criteria. The teacher chooses how to teach and may recommend progression, but cannot rewrite the objective, weaken mastery criteria, or certify mastery. The independent progression/evaluation path remains authoritative.

The learner profile stores concept-level evidence. Familiar associations may be selected only when the associated concept has independent evidence; otherwise the reference policy chooses a symbolic illustration plan. The current text-only student receives an illustration plan, not image perception.

The teacher receives an evaluated response summary, not a raw answer to reuse as a target. A weight-update decision can reference only pending \`VerifiedTeachingTarget\` records with a source reference and verifier kind. The teacher only requests an update; the training engine must validate and execute it. It does not directly access model weights or the optimizer.

## Provider boundary

\`RuleBasedTeacher\` is the deterministic local reference policy. It performs no network calls and does not invoke an external LLM. Future teacher providers may implement \`TeacherAdapter\`; all proposals still pass through \`TeacherDecisionEngine\` validation. Paid services require owner approval.

The decision engine is not yet wired into the live Academy runner or incremental training loop. This implementation establishes and tests the decision contract; orchestration and actual weight-update integration are later work.

See [Teacher Contract](../../../docs/product/TEACHER_CONTRACT.md), [Academy learning contract](../../../docs/product/LEARNING_CONTRACT.md), and [ADR 0010](../../../docs/architecture/adr/0010-adaptive-teacher-decision-engine.md).
