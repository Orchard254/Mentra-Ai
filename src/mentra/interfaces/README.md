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
