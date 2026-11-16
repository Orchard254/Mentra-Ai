# orchestration subsystem

**Status:** implemented (bounded, dependency-injected lesson coordinator).  
**Responsibility:** Coordinate auditable teacher/student/evaluator/training turns without owning model, curriculum, evaluation or checkpoint state.

## Current boundary

- `runner.py` implements a bounded adaptive lesson session with explicit ports for instructional material, student attempts, independent evaluation, progression verification and verified micro-updates.
- Raw student answers are passed only to the independent evaluator and are not included in teacher context or trace events.
- Teacher decisions are validated by `TeacherDecisionEngine`; advancement requires a separate progression verifier.
- Micro-update requests fail closed unless a training port is configured and returns evidence of the same student, exact verified target set, changed weights and distinct candidate checkpoint fingerprints.
- Session traces are returned as immutable in-memory records. Persistence, external teacher providers, hosted jobs and CLI integration are not included.

## Important integration gap

The native V2 adapter is implemented in training/teacher_updates.py and uses the V2 BPE/4096-token trainer, exact optimizer recovery and the 15% prior-lesson rehearsal policy. Each micro-update writes an immutable unaccepted candidate step descended from the original accepted parent. The accepted ledger remains read-only; final lesson acceptance still requires independent new-skill and prior-skill review. Do not substitute the legacy byte-model Academy stage trainer.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`. Keep the domain below 400 physical lines, use injected ports, and introduce no import-time I/O, network access or training.
