# ADR 0011 — Auditable adaptive lesson orchestration

**Status:** native V2 student, authored-answer evaluator, sealed transfer/retention progression and durable session records wired; training and promotion remain unexecuted  
**Issue:** [#180](https://github.com/Orchard254/Mentra-Ai/issues/180)  
**Scope:** coordinate curriculum, teacher decisions, student interaction, independent evaluation and safe training requests; no neural architecture change

## Context

The Curriculum–Teacher–Student Contract (ADR 0010 and `docs/product/TEACHER_CONTRACT.md`) defines the authority boundary: the curriculum owns objectives and mastery criteria, the teacher adapts instruction, the student develops capability, and independent evidence determines progress.

The teacher decision engine and bounded lesson coordinator are implemented. The V2 language trainer supports teacher-selected TRAIN source subsets and exact candidate recovery. The local interface adapter now resolves the exact accepted/candidate checkpoint for native V2 inference, presents authored TRAIN practice, and grades only against its exact authored answer key. It cannot certify transfer, retention or mastery; those operations fail closed until independent probe catalogs and evaluators exist.

## Decision

1. Activate orchestration only as a coordinator. It may depend on curriculum, teachers, evaluation, training and artifact interfaces; none of those lower-level domains may import orchestration.
2. Implement a typed, dependency-injected lesson runner. Student interaction, independent evaluation, instructional content resolution, verified-target lookup and training execution are explicit ports. Importing the module performs no I/O, network access or training.
3. Each turn follows the auditable order: resolve instructional action → present bounded instruction/task → collect student attempt → independently evaluate → construct a typed `StudentResponse` → ask `TeacherDecisionEngine` for the next decision → execute only the validated action → append a structured trace event.
4. The raw student answer is passed only to the independent evaluator and is never placed in the teacher context or a training target. A training target must be a separately verified source record with concept, source reference and verifier provenance.
5. Teacher requests for weight updates are requests, not authority to train. The training port must validate every selected target against the verified-target store, enforce one-concept batches, preserve the same student lineage and return auditable update evidence. The native adapter opens from the hash-verified accepted V2 ledger, uses the existing 15% prior-lesson rehearsal policy, resumes each immutable candidate step with its exact optimizer state, and leaves the accepted ledger untouched. If any provenance or lineage check fails, the session fails closed.
6. Transfer and retention assessments are independent evaluator operations. A teacher `ADVANCE` decision is a recommendation only; progression is permitted only after curriculum-owned criteria are independently satisfied.
7. Session traces are append-only in-memory values returned to the caller. A separate `orchestration.sessions` adapter can persist hash-chained, answer-free records when a caller explicitly requests it; the runner itself performs no I/O. Hosted jobs, provider integrations and observability backends remain outside this implementation. The local V2 adapter composes the real model-only inference API with exact SHA-256 checkpoint resolution and a TRAIN-only authored answer evaluator.
8. Unit tests use deterministic fakes to test orchestration behavior. Passing fake-port tests is not evidence that the neural student learned a skill.

## Explicit non-goals

- No new student, model, tokenizer, optimizer or checkpoint format.
- No training run, accepted-checkpoint mutation or promotion.
- No external LLM teacher, network service, paid API or generated lesson content.
- No bypass of the accepted checkpoint registry or Academy evaluation/examination split.
- No use of the legacy byte-model Academy stage trainer for the native V2 student.
- No background worker, CLI command or public API; persistence is a caller-invoked local adapter only.

## Consequences

The orchestration domain remains provider-neutral and delegates native training to the training subsystem. The native adapter applies teacher-directed updates to the actual V2 Transformer and preserves the optimizer across candidate steps. The local student/evaluator adapters now close the inference and authored-practice loop. TRAIN answer-key reproduction is deliberately not treated as transfer or retention; no candidate is accepted and no mastery is certified by this integration.

The bounded coordinator is implemented in `src/mentra/orchestration/runner.py`; the native trainer adapter is `src/mentra/training/teacher_updates.py`; local V2 lesson composition is `src/mentra/interfaces/adaptive.py`; native sealed assessment is `src/mentra/interfaces/probes.py`; and durable session evidence is `src/mentra/orchestration/sessions.py`. Focused contract tests cover authored grading, verified targets, checkpoint binding, transfer/retention gates, progression blocking and tamper-evident session records. No training or final lesson qualification/promotion was executed by this work; that remains a separately authorized step. See [adaptive lesson implementation status](../../product/ADAPTIVE_LESSON_IMPLEMENTATION.md).

## Independent assessment follow-up

The evaluation domain now provides hash-pinned sealed adaptive probe loading and report-level transfer/retention gates in `evaluation/academy.py`:

- Transfer catalogs must be explicitly scoped by concept and probe type, use the sealed examination split, include category and source-family provenance, and be disjoint from TRAIN/development source families and fitted tokenizer vocabulary.
- Transfer qualification is category-level and requires caller-supplied minimum accuracy and minimum category coverage; no arbitrary universal threshold is silently chosen.
- Retention compares parent and candidate reports against the exact same hashed probe catalog. Only items the parent answered correctly count as previously demonstrated; if the parent demonstrated none, the result is `not_previously_mastered`, not forgetting.
- These helpers are read-only and do not train, mutate checkpoints or promote a candidate.

`NativeProbeAssessor` now wires those report-level evaluators into progression. It resolves only the accepted parent and the exact candidate, requires the candidate to descend from that parent, scores sealed transfer on the active objective and parent-relative retention on prior-skill catalogs, and fails closed on missing lineage, missing evidence or a measured regression. `CurriculumProgressionVerifier` additionally enforces curriculum-owned prerequisite and mastery status. No learning claim follows from these engineering tests alone.
