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

The existing Academy stage trainer does not yet expose the safe within-lesson micro-update port required by the contract. Do not adapt it by chaining unaccepted candidate checkpoints through the accepted-parent registry. A native adapter must be designed and tested against verified V2 lesson sources before this runner can update the actual student.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`. Keep the domain below 400 physical lines, use injected ports, and introduce no import-time I/O, network access or training.
