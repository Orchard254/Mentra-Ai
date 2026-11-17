# Mentra AI — Curriculum–Teacher–Student Contract

**Version:** 0.1  
**Accepted:** 2026-11-16  
**Status:** Product and architecture contract for Mentra V2

## 1. Governing principle

**The curriculum guides both teacher and student. The teacher is responsible for how the student learns.**

The curriculum defines the learning destination and the evidence required to reach it. The teacher chooses and adapts the instructional route. The student develops the capability through its own attempts, feedback and native weight updates.

## 2. Curriculum — shared learning framework

The curriculum defines:

- Learning objectives and expected capabilities.
- Concepts and their prerequisite relationships.
- Required learning outcomes.
- Mastery, transfer and retention criteria.
- The boundaries of each lesson and its independent assessments.

The curriculum is not a rigid teaching script. It does not need to prescribe every example, analogy, explanation or exercise. Those are instructional decisions for the teacher.

## 3. Teacher — instructional authority

The teacher interprets the curriculum and decides how to help the student reach its objectives. It is responsible for:

- Choosing how to introduce a concept.
- Decomposing difficult concepts into smaller unmet prerequisites.
- Selecting worked examples, hints, explanations, illustrations and familiar associations.
- Matching explanations to the student's demonstrated level.
- Deciding when to fade assistance and request an independent attempt.
- Diagnosing errors and changing strategy when the current approach fails.
- Deciding when a small sequence of verified targets is ready for a weight update.
- Requesting transfer and retention assessments.
- Recommending when the student is ready for the next curriculum objective.

The teacher may adapt the method and pace, but may not silently change the curriculum objective, prerequisites or mastery criteria to make progress appear successful.

The teacher may recommend advancement. It does not independently certify mastery, accept a checkpoint or bypass the evaluation/progression authority.

## 4. Student — developing model

The student receives instruction, attempts tasks, makes mistakes, receives feedback, and develops capabilities through updates to its own neural weights.

A student mistake is diagnostic evidence. It is not automatically a correct training target. Training targets must come from curriculum answer keys, deterministic verifiers or independent review, with source provenance.

The teacher never substitutes for the student at inference.

## 5. Teacher decision contract

The decision engine receives:

1. **Curriculum context:** active objective, full prerequisite graph and curriculum-owned mastery criteria.
2. **Learner profile:** concept-level states, observed attempts/errors, independent evidence, transfer/retention evidence and demonstrated associations.
3. **Latest response:** evaluated correctness, assistance level, attempt count and diagnosed error type. The response summary does not expose a raw student answer as a training target.
4. **Pending verified targets:** references to target records with a source and verifier, available for a possible micro-update.

It returns a structured teaching decision containing:

- The unchanged active objective ID.
- The concept to teach or assess.
- The next instructional action and strategy.
- The illustration mode and IDs of demonstrated associations, if any.
- A brief describing the intended teaching action and its rationale.
- Verified target IDs only when requesting a weight update.

The teacher is a deterministic local pipeline, not a larger model. It selects instructional actions from the curriculum and verified learner evidence; it never generates the student's answer and never substitutes for the student at inference. The coding agent authors the datasets and the pipeline, but is not a teacher model connected to the student. Every decision passes the same local validation, and no external service or larger model is used or required.

## 6. Adaptive teaching behavior

The initial reference policy follows this evidence-led sequence:

1. If a prerequisite is missing, teach the deepest unmet prerequisite first.
2. Introduce an unknown concept with a small worked example.
3. Use scaffolded practice after introduction.
4. After an incorrect first attempt, offer a limited hint without revealing the answer.
5. If errors persist, change the explanation or association instead of repeating the same wording.
6. After a correct guided response, fade assistance and request an independent attempt.
7. After independent evidence, assess transfer on unfamiliar examples.
8. After transfer evidence, assess retention separately.
9. Recommend advancement only when the curriculum's mastery status and prerequisite requirements are met.

These are the current local policy decisions. They do not change the curriculum's objectives or criteria, which remain authoritative. No larger or external teacher is assumed.

## 7. Associations and illustrations

A familiar association may be used only when the learner profile records independent evidence for that associated concept. The teacher must not claim the student knows an association merely because it was previously shown.

If no demonstrated association is available, the reference policy selects a symbolic illustration plan. The current V2 student is text-only; symbolic illustrations and text-described associations are not visual perception. True image understanding requires a visual model capability and its own data.

## 8. Incremental weight-update boundary

The teacher may request an update after a small sequence of verified targets. The local reference policy uses a configurable minimum target count (default three) as its initial micro-sequence boundary.

A weight-update request contains only IDs from pending \`VerifiedTeachingTarget\` records. Each record must identify its concept, source and verifier kind. Raw student answers, unverified teacher explanations and assessment/examination answers are not accepted as targets.

The teacher does not execute backpropagation, select optimizer internals or modify model weights. The training engine validates the referenced source records, applies the permitted update and returns evidence to the teacher for the next decision.

## 9. Safety and acceptance boundaries

- Curriculum objectives and mastery criteria cannot be changed by a teacher proposal.
- Prerequisite decomposition must not skip a deeper unmet prerequisite.
- Familiar associations require independent learner evidence.
- Only verified target references can be included in a weight-update request.
- A training loss decrease is not mastery evidence.
- Guided success is not independent understanding.
- Transfer and retention require separate evidence.
- The teacher's advance recommendation is not checkpoint acceptance.
- The native student remains independently runnable without a teacher call.
- External paid teacher services require owner approval.

## 10. Implementation status

The current implementation provides typed contracts, a deterministic local reference policy, provider-neutral adapter protocol, decision validation and focused unit/architecture tests.

The decision engine is wired into the native V2 lesson runner with the exact-checkpoint student adapter, authored TRAIN answer grading, verified micro-update training port, sealed transfer/retention assessor and fail-closed progression controller. A strict JSON configuration and `mentra v2 adaptive-lesson --config <file>` construct the authoritative curriculum context and compose the native ports against hash-pinned probe catalogs. Durable answer-free, hash-chained session records are available through `mentra.orchestration.sessions`. No external teacher model or paid provider is connected. The integration does not modify the Transformer, tokenizer, optimizer, accepted weights or checkpoint lineage, and it does not train or promote a candidate by itself. See [adaptive lesson implementation status](ADAPTIVE_LESSON_IMPLEMENTATION.md).

**The curriculum guides. The teacher teaches. The student learns. Evidence determines progress.**
