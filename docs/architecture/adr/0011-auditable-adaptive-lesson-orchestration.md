# ADR 0011 — Auditable adaptive lesson orchestration

**Status:** implemented as a bounded coordinator with a native V2 micro-update adapter; live student/evaluator wiring and promotion review remain pending  
**Issue:** [#180](https://github.com/Orchard254/Mentra-Ai/issues/180)  
**Scope:** coordinate curriculum, teacher decisions, student interaction, independent evaluation and safe training requests; no neural architecture change

## Context

The Curriculum–Teacher–Student Contract (ADR 0010 and `docs/product/TEACHER_CONTRACT.md`) defines the authority boundary: the curriculum owns objectives and mastery criteria, the teacher adapts instruction, the student develops capability, and independent evidence determines progress.

The teacher decision engine is implemented, but it is not connected to a live lesson loop. The orchestration domain is reserved. The existing V2 Academy stage trainer is bounded and validates continuation from an accepted checkpoint registry. It is not a general within-lesson micro-update API and must not be bypassed by treating an unaccepted candidate as an accepted parent.

## Decision

1. Activate orchestration only as a coordinator. It may depend on curriculum, teachers, evaluation, training and artifact interfaces; none of those lower-level domains may import orchestration.
2. Implement a typed, dependency-injected lesson runner. Student interaction, independent evaluation, instructional content resolution, verified-target lookup and training execution are explicit ports. Importing the module performs no I/O, network access or training.
3. Each turn follows the auditable order: resolve instructional action → present bounded instruction/task → collect student attempt → independently evaluate → construct a typed `StudentResponse` → ask `TeacherDecisionEngine` for the next decision → execute only the validated action → append a structured trace event.
4. The raw student answer is passed only to the independent evaluator and is never placed in the teacher context or a training target. A training target must be a separately verified source record with concept, source reference and verifier provenance.
5. Teacher requests for weight updates are requests, not authority to train. The training port must validate every selected target against the verified-target store, enforce one-concept batches, preserve the same student lineage and return auditable update evidence. The native adapter opens from the hash-verified accepted V2 ledger, uses the existing 15% prior-lesson rehearsal policy, resumes each immutable candidate step with its exact optimizer state, and leaves the accepted ledger untouched. If any provenance or lineage check fails, the session fails closed.
6. Transfer and retention assessments are independent evaluator operations. A teacher `ADVANCE` decision is a recommendation only; progression is permitted only after curriculum-owned criteria are independently satisfied.
7. Session traces are append-only in-memory values returned to the caller. Persistence, hosted jobs, provider integrations and observability backends are outside this first implementation.
8. Unit tests use deterministic fakes to test orchestration behavior. Passing fake-port tests is not evidence that the neural student learned a skill.

## Explicit non-goals

- No new student, model, tokenizer, optimizer or checkpoint format.
- No training run, accepted-checkpoint mutation or promotion.
- No external LLM teacher, network service, paid API or generated lesson content.
- No bypass of the accepted checkpoint registry or Academy evaluation/examination split.
- No claim that the current Academy trainer already supports within-lesson micro-updates.
- No persistence service, background worker, CLI command or public API.

## Consequences

The orchestration domain remains provider-neutral and delegates native training to the training subsystem. The native adapter now applies teacher-directed updates to the actual V2 Transformer and preserves the optimizer across candidate steps. It does not evaluate mastery or promote candidates; the lesson still needs independent new-skill and prior-skill review before acceptance.

The bounded coordinator is implemented in `src/mentra/orchestration/runner.py`; the native adapter is `src/mentra/training/teacher_updates.py`. Focused unit/integration tests and architecture boundaries cover both. The issue remains open for full live V2 student/evaluator integration and final lesson qualification/promotion workflow.