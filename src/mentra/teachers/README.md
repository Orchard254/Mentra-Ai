# teachers subsystem

**Status:** reserved.  
**Responsibility:** Generate optional independently verified lesson candidates.

**Reserved extension point:** the first candidate implementation is `adapter.py` and must be created only with a real implementation, independent tests (`tests/unit/test_teachers.py`), a documented issue, and an architecture review. No empty Python placeholder modules are permitted.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Teaching protocol:** small verified worked examples, scaffolded missing-letter/missing-word practice, gradually removed hints, independent unfamiliar tasks, and alternative structured explanations for persistent mistakes. Correct-answer targets require deterministic or trusted independent verification. External teacher LLMs generate candidate lessons only, never student inference; paid services require owner approval. Ordinary supervised loss is not inherently reinforcement learning. See [Academy contract](../../../docs/product/LEARNING_CONTRACT.md).
