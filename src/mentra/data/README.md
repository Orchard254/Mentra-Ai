# data subsystem

**Status:** active.  
**Responsibility:** Verify, partition, deduplicate, and trace licensed training data.

The first maintained implementation is `corpus.py`. Contract test: `tests/unit/test_data.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.
