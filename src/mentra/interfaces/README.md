# interfaces subsystem

**Status:** active.  
**Responsibility:** Expose stable CLI and local adaptive-lesson adapters for native V2 inference, authored TRAIN grading and safe checkpoint resolution.

- `cli.py` remains the stable command-line interface.
- `adaptive.py` composes the native V2 student, authored TRAIN instruction provider, exact curriculum-answer evaluator, checkpoint resolver, teacher decision engine and native micro-update trainer.
- The student resolves only the accepted checkpoint or the active trainer candidate by exact SHA-256 identity.
- The evaluator grades only exact normalized answers from authored TRAIN question/answer pairs. Only correct, answer-key-verified items become training targets.
- TRAIN answer keys cannot certify independent transfer, retention or curriculum mastery. Transfer and retention actions fail closed until separate approved probe catalogs and evaluators are supplied.
- The composition factory does not start training, accept candidates, persist sessions or run an experiment.

Contract tests: `tests/unit/test_interfaces.py` and `tests/unit/test_adaptive_interfaces.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.


## Progression verification boundary

The lesson runner passes the exact active candidate checkpoint SHA-256 to the progression verifier. The default `CurriculumProgressionVerifier` fails closed: without a configured independent assessor it cannot advance. A configured assessor must return evidence bound to that same checkpoint and active concept, with both unseen transfer and parent-relative retention passing. The verifier also checks curriculum prerequisite evidence and the curriculum-owned mastery status.

The sealed-probe scoring helpers exist in `evaluation/academy.py`, but a native assessor that resolves and scores the accepted parent and candidate checkpoints against curriculum-selected catalogs is not yet configured by `build_native_lesson_runner`. Therefore the standard factory intentionally cannot certify progression yet.
